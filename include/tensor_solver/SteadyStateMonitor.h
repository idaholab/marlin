/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "InputParameters.h"
#include "MarlinTypes.h"

class TensorOperatorBase;

/**
 * Convergence check over a solver's substeps: the relative change in the L1 norm of a buffer
 * between two checks, sum |u - u_prev| / sum |u| over the owned cells of every rank. The substep
 * loop stops once the change is below steady_state_tolerance, and the time step fails when it is
 * NaN (a diverged solve).
 */
class SteadyStateMonitor
{
public:
  static InputParameters validParams();

  /// the monitor of solver (inactive unless the solver declares and sets steady_state_buffer)
  SteadyStateMonitor(TensorOperatorBase & solver);

  /// the outcome of a check
  enum class Status
  {
    CONTINUE,
    STEADY,
    DIVERGED
  };

  /**
   * Check the change after substep (counted from 0 in the time step): every check_interval-th
   * substep, log the change and report DIVERGED on NaN; STEADY once the last change is below the
   * tolerance. On DIVERGED the caller fails the time step and stops the substep loop.
   */
  Status check(unsigned int substep);

  /// whether a buffer is monitored (only then can check() report DIVERGED)
  bool active() const { return _buffer; }

private:
  /// the relative L1 change since the previous check (1 on the first check)
  void computeChange();

  const TensorOperatorBase & _solver;

  /// the monitored buffer (with the problem's ghost layers), or nullptr
  const torch::Tensor * const _buffer;
  const Real _tolerance;
  const unsigned int _interval;

  /// the owned cells at the previous check
  torch::Tensor _previous;

  /// the last change; 1 until the first comparison
  Real _change = 1;
};
