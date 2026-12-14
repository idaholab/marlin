/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorSolver.h"

class Lattice;

/**
 * LBM Stream object
 */
class LBMStream : public TensorSolver
{
public:
  static InputParameters validParams();

  LBMStream(const InputParameters & parameters);

protected:
  const Lattice & _lattice;

  /// stream, then apply the population boundary conditions, then run the root compute
  virtual void substep() override;

  /// streaming reads the previous substep's distributions as its old state
  virtual bool advancesStateEverySubstep() const override { return true; }

  /// stream the old distributions of every variable into its buffer
  void stream();

  struct Variable
  {
    torch::Tensor & _u;
    const std::vector<torch::Tensor> & _f_old;
  };

  std::vector<Variable> _variables;
  const unsigned int _radius;

  /// lattice shift (ex, ey, ez) of every direction, extracted from the stencil on first use
  std::vector<std::array<int64_t, 3>> _shifts;

  /// storage for the next streamed state of variable v (see _spare)
  torch::Tensor nextBuffer(std::size_t v, const torch::Tensor & u);

  /// per variable: the tensor replaced on the previous substep, reused once it is unreferenced
  std::vector<torch::Tensor> _spare;
};
