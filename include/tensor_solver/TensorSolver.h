/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperatorBase.h"
#include "SteadyStateMonitor.h"
#include <ATen/core/TensorBody.h>

/**
 * TensorSolver object (this is mostly a compute object)
 */
class TensorSolver : public TensorOperatorBase
{
public:
  static InputParameters validParams();

  TensorSolver(const InputParameters & parameters);

  virtual void computeBuffer() override;

  virtual void updateDependencies() override final;

  /// Solvers have iterative algorithms with data-dependent control flow
  virtual bool supportsJIT() const override { return false; }

  /// the convergence check over the substeps (active when the solver sets steady_state_buffer)
  SteadyStateMonitor & steadyState() { return _steady_state; }

protected:
  const std::vector<torch::Tensor> &
  getBufferOld(const std::string & param, unsigned int max_states, unsigned int ghost_layers = 0);
  const std::vector<torch::Tensor> & getBufferOldByName(const TensorInputBufferName & buffer_name,
                                                        unsigned int max_states,
                                                        unsigned int ghost_layers = 0);

  void gatherDependencies();
  void forwardBuffers();

  /// perform the actual solver substep
  virtual void substep() = 0;

  /**
   * Whether every buffer's history moves before each substep (the first substep of a time step
   * included), so a substep reads the previous substep's state as its old state. Otherwise the
   * history moves between substeps and MOOSE moves it at the time step boundary.
   */
  virtual bool advancesStateEverySubstep() const { return false; }

  /// Number of substeps per time step
  const unsigned int _substeps;

  /// current substep number
  unsigned int _substep;

  /// references to the substep dt/time managed by the TensorProblem
  Real & _sub_dt;
  Real & _sub_time;

  /// MOOSE timestep
  const Real & _dt;
  const Real & _dt_old;

  /// root compute for the solver
  std::shared_ptr<TensorOperatorBase> _compute;

  /// forwarded buffers
  std::vector<std::pair<torch::Tensor &, const torch::Tensor &>> _forwarded_buffers;

  /// see steadyState()
  SteadyStateMonitor _steady_state;
};
