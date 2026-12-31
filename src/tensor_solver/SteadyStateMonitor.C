/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "SteadyStateMonitor.h"
#include "TensorOperatorBase.h"
#include "DomainAction.h"

InputParameters
SteadyStateMonitor::validParams()
{
  InputParameters params = emptyInputParameters();
  params.addParam<TensorInputBufferName>(
      "steady_state_buffer",
      "Buffer whose change monitors convergence over the substeps of a time step (e.g. a speed, "
      "a density or an order parameter): every check_interval substeps the change is the "
      "relative change in its L1 norm since the previous check. The substeps stop once it is "
      "below steady_state_tolerance, and the time step fails if it is NaN.");
  params.addParam<Real>("steady_state_tolerance",
                        1.0e-10,
                        "The substeps stop once the change of steady_state_buffer is below this.");
  params.addRangeCheckedParam<unsigned int>(
      "check_interval",
      1,
      "check_interval > 0",
      "Number of substeps between two checks (and log lines) of steady_state_buffer.");
  return params;
}

SteadyStateMonitor::SteadyStateMonitor(TensorOperatorBase & solver)
  : _solver(solver),
    // read after the solver's root compute has run, so it is not an input of the solver (which
    // would also tie it to the solver's ghost layers)
    _buffer(solver.isParamValid("steady_state_buffer")
                ? &solver._tensor_problem.getBuffer(
                      solver.getParam<TensorInputBufferName>("steady_state_buffer"))
                : nullptr),
    _tolerance(_buffer ? solver.getParam<Real>("steady_state_tolerance") : 0),
    _interval(_buffer ? solver.getParam<unsigned int>("check_interval") : 1)
{
}

SteadyStateMonitor::Status
SteadyStateMonitor::check(unsigned int substep)
{
  if (!_buffer)
    return Status::CONTINUE;

  if (substep % _interval == 0)
  {
    computeChange();
    if (std::isnan(_change))
    {
      _solver._console << COLOR_RED << "Aborting at Lattice Boltzmann Substep " << substep
                       << ", Residual " << _change << COLOR_DEFAULT << std::endl;
      return Status::DIVERGED;
    }
    _solver._console << COLOR_WHITE << "Lattice Boltzmann Substep " << substep << ", Residual "
                     << _change << COLOR_DEFAULT << std::endl;
  }

  return _change < _tolerance ? Status::STEADY : Status::CONTINUE;
}

void
SteadyStateMonitor::computeChange()
{
  const auto owned = _solver.ownedBlock(*_buffer);

  if (_previous.numel() == 0)
  {
    _previous = owned.clone();
    _change = 1.0;
    return;
  }

  // both sums in one device-to-host transfer and one reduction
  const auto current = owned.sum();
  _previous.sub_(owned).abs_();
  const auto sums_cpu =
      torch::stack({current, _previous.sum()}).to(torch::kCPU).to(torch::kFloat64);
  std::vector<Real> sums{sums_cpu[0].item<Real>(), sums_cpu[1].item<Real>()};
  _solver._domain.comm().sum(sums);
  const Real sum_current = sums[0];
  const Real sum_diff = sums[1];

  _change = (sum_current == 0 || sum_diff == 0) ? 1.0 : sum_diff / sum_current;

  _previous.copy_(owned);
}
