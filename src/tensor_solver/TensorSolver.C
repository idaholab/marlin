/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "TensorSolver.h"
#include "TensorProblem.h"
#include "IterativeTensorSolverInterface.h"
#include "MarlinTypes.h"

#include "Executioner.h"
#include "FixedPointSolve.h"

InputParameters
TensorSolver::validParams()
{
  InputParameters params = TensorOperatorBase::validParams();
  params.addClassDescription("TensorSolver object.");
  params.registerBase("TensorSolver");

  params.addParam<TensorComputeName>(
      "root_compute",
      "Primary compute object that updates the buffers. This is usually a "
      "ComputeGroup object. A ComputeGroup encompassing all computes will be generated "
      "automatically if the user does not provide this parameter.");

  params.addParam<unsigned int>("substeps", 1, "Solver substeps per time step.");
  params += SteadyStateMonitor::validParams();

  params.addParam<std::vector<TensorOutputBufferName>>(
      "forward_buffer",
      {},
      "These buffers are updated with the corresponding buffers from forward_buffer_old. No "
      "integration is performed. Buffer forwarding is used only to resolve cyclic dependencies.");
  params.addParam<std::vector<TensorInputBufferName>>(
      "forward_buffer_new", {}, "New values to update `forward_buffer` with.");

  return params;
}

TensorSolver::TensorSolver(const InputParameters & parameters)
  : TensorOperatorBase(parameters),
    _substeps(getParam<unsigned int>("substeps")),
    // it is the derived solver's responsibility to update the _sub_dt and _sub_time (we can
    // probably come up with a better design here)
    // TODO: LBM doesn't need those :-/ - need a base class :-D
    _sub_dt(_tensor_problem.subDt()),
    _sub_time(_tensor_problem.subTime()),
    _dt(_tensor_problem.dt()),
    _dt_old(_tensor_problem.dtOld()),
    _steady_state(*this)
{
  const auto & forward_buffer_names = getParam<TensorOutputBufferName, TensorOutputBufferName>(
      "forward_buffer", "forward_buffer_new");
  for (const auto & [forward_buffer, forward_buffer_new] : forward_buffer_names)
    _forwarded_buffers.emplace_back(getOutputBufferByName(forward_buffer),
                                    getInputBufferByName(forward_buffer_new));
}

const std::vector<torch::Tensor> &
TensorSolver::getBufferOld(const std::string & param,
                           unsigned int max_states,
                           unsigned int ghost_layers)
{
  return getBufferOldByName(getParam<TensorInputBufferName>(param), max_states, ghost_layers);
}

const std::vector<torch::Tensor> &
TensorSolver::getBufferOldByName(const TensorInputBufferName & buffer_name,
                                 unsigned int max_states,
                                 unsigned int ghost_layers)
{
  _input_buffer_ghost_layers[buffer_name] =
      std::max(_input_buffer_ghost_layers[buffer_name], ghost_layers);
  _tensor_problem.registerGhostLayerRequest(buffer_name, ghost_layers);
  // the solver moves the history it reads
  _history_buffers.insert(buffer_name);
  return _tensor_problem.getBufferOld(buffer_name, max_states, ghost_layers);
}

void
TensorSolver::updateDependencies()
{
  // the compute that's being solved for (usually a ComputeGroup)
  const auto & root_name = getParam<TensorComputeName>("root_compute");
  for (const auto & cmp : _tensor_problem.getComputes())
    if (cmp->name() == root_name)
    {
      _compute = cmp;
      _compute->updateDependencies();

      _owned_buffers.clear();
      _compute->writtenBuffers(_owned_buffers);
      _owned_buffers.insert(_supplied_buffers.begin(), _supplied_buffers.end());
      _owned_buffers.insert(_history_buffers.begin(), _history_buffers.end());
      addOwnedBuffers(_owned_buffers);
      return;
    }

  paramError("root_compute", "Compute object not found.");
}

void
TensorSolver::forwardBuffers()
{
  for (const auto & [forward_buffer, forward_buffer_new] : _forwarded_buffers)
    forward_buffer = forward_buffer_new;
}

void
TensorSolver::computeBuffer()
{
  _sub_time = _time;
  _sub_dt = _dt / _substeps;
  _failed = false;

  // MOOSE retries a failed time step from the buffers as the failure left them. A solver that can
  // fail the step after its earlier substeps moved its buffers and their history keeps a copy of
  // them to return to. Lattice Boltzmann keeps none: its substeps do not depend on dt, so a retry
  // repeats the failure, and its populations are large.
  const bool can_fail =
      dynamic_cast<const IterativeTensorSolverInterface *>(this) || _steady_state.active();
  const bool keep_state = can_fail && _substeps > 1 && !advancesStateEverySubstep();
  if (keep_state)
    _tensor_problem.saveBufferStates(_owned_buffers);

  for (_substep = 0; _substep < _substeps; _substep++)
  {
    if (advancesStateEverySubstep())
      _tensor_problem.advanceBufferStates(_owned_buffers);

    // each substep reads the inputs the previous one wrote: exchange the ghost layers the solver
    // requested on them (after the state moved, as the substep reads the moved state)
    _tensor_problem.exchangeInputGhostLayers(*this);

    // perform the actual sub timestep
    substep();
    if (_failed)
      break;

    const auto status = _steady_state.check(_substep);
    if (status == SteadyStateMonitor::Status::DIVERGED)
    {
      failStep();
      break;
    }

    _tensor_problem.countSubstep();

    // increment substep time
    _sub_time += _sub_dt;

    if (status == SteadyStateMonitor::Status::STEADY)
      break;

    // we skip the advance on the last substep because MOOSE advances every buffer at the time
    // step boundary; like that one, it moves no history in the first time step, which holds only
    // the initial conditions
    if (!advancesStateEverySubstep() && _substep < _substeps - 1 && _tensor_problem.timeStep() > 1)
      _tensor_problem.advanceBufferStates(_owned_buffers);
  }

  if (keep_state)
  {
    if (_failed)
      _tensor_problem.restoreBufferStates(_owned_buffers);
    else
      _tensor_problem.clearSavedBufferStates(_owned_buffers);
  }
}

void
TensorSolver::failStep()
{
  _tensor_problem.getMooseApp().getExecutioner()->fixedPointSolve().failStep();
  _failed = true;
}
