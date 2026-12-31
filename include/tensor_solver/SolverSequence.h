/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorSolver.h"
#include "IterativeTensorSolverInterface.h"

/**
 * Operator splitting of several solvers on one grid. Every time step runs the child solvers
 * (declared under [TensorSolver/Solvers]) in the order of `solvers`, each over the whole step
 * with its own root compute and substeps (Lie splitting). The children couple through the
 * buffers they share: a child reads what the children before it wrote in this step, and what
 * the children after it wrote in the previous step.
 */
class SolverSequence : public TensorOperatorBase, public IterativeTensorSolverInterface
{
public:
  static InputParameters validParams();

  SolverSequence(const InputParameters & parameters);

  /// add a child solver; the CreateTensorSolverAction calls this for every block under
  /// [TensorSolver/Solvers]
  void addSolver(std::shared_ptr<TensorSolver> solver);

  virtual void updateDependencies() override;

  /// run the children in order
  virtual void computeBuffer() override;

  /// solvers have iterative algorithms with data-dependent control flow
  virtual bool supportsJIT() const override { return false; }

protected:
  /// the child solvers in the order of `solvers`
  std::vector<std::shared_ptr<TensorSolver>> _solvers;

  /// each buffer's history moves in one child only
  void checkOwnedBuffers() const;

  /// true with a lattice Boltzmann child, and the time step of its first step (0 before it)
  bool _has_lbm = false;
  Real _lattice_dt = 0.0;
};
