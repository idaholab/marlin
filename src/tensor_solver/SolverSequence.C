/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "SolverSequence.h"
#include "LBMSolver.h"
#include "TensorProblem.h"

#include "Executioner.h"
#include "FixedPointSolve.h"

registerMooseObject("MarlinApp", SolverSequence);

InputParameters
SolverSequence::validParams()
{
  InputParameters params = TensorOperatorBase::validParams();
  params.registerBase("TensorSolver");
  params.addRequiredParam<std::vector<std::string>>(
      "solvers",
      "The child solvers, declared under `[TensorSolver/Solvers]`, in the order they run in every "
      "time step.");
  params.addClassDescription(
      "Runs several solvers in sequence on one grid in every time step (Lie operator splitting), "
      "coupled through the buffers they share.");
  return params;
}

SolverSequence::SolverSequence(const InputParameters & parameters)
  : TensorOperatorBase(parameters), IterativeTensorSolverInterface()
{
  _is_converged = true;
}

void
SolverSequence::addSolver(std::shared_ptr<TensorSolver> solver)
{
  const auto & names = getParam<std::vector<std::string>>("solvers");
  if (std::find(names.begin(), names.end(), solver->name()) == names.end())
    paramError("solvers", "The solver '", solver->name(), "' is declared but not listed here.");
  _solvers.push_back(solver);
}

void
SolverSequence::updateDependencies()
{
  // the children in the order of `solvers`
  const auto & names = getParam<std::vector<std::string>>("solvers");
  std::vector<std::shared_ptr<TensorSolver>> ordered;
  for (const auto & name : names)
  {
    const auto it = std::find_if(_solvers.begin(),
                                 _solvers.end(),
                                 [&name](const auto & solver) { return solver->name() == name; });
    if (it == _solvers.end())
      paramError("solvers", "No solver '", name, "' is declared under [TensorSolver/Solvers].");
    if (std::find(ordered.begin(), ordered.end(), *it) != ordered.end())
      paramError("solvers", "The solver '", name, "' is listed twice.");
    ordered.push_back(*it);
  }
  _solvers = ordered;

  for (auto & solver : _solvers)
    solver->updateDependencies();
  checkOwnedBuffers();

  // a lattice Boltzmann child advances in lattice units, which the grid maps to physical ones:
  // the lattice spacing is the grid spacing, and a lattice time unit is the step over the
  // child's substeps. The lattice is square (cubic), so the spacing is the same on every axis.
  for (const auto & solver : _solvers)
    if (const auto * lbm = dynamic_cast<const LBMSolver *>(solver.get()))
    {
      const auto & dx = _domain.getGridSpacing();
      for (const auto d : make_range(1u, _dim))
        if (!MooseUtils::relativeFuzzyEqual(dx(d), dx(0)))
          lbm->mooseError("The lattice Boltzmann solver of a SolverSequence needs the same grid "
                          "spacing on every axis (a lattice spacing), but it is ",
                          dx(0),
                          " along x and ",
                          dx(d),
                          " along axis ",
                          d,
                          ".");
      _has_lbm = true;
    }
}

void
SolverSequence::checkOwnedBuffers() const
{
  // two children moving the same history would shift it twice per step
  std::map<std::string, const TensorSolver *> owner;
  for (const auto & solver : _solvers)
    for (const auto & name : solver->ownedBuffers())
    {
      const auto [it, inserted] = owner.emplace(name, solver.get());
      if (!inserted)
        paramError("solvers",
                   "The buffer '",
                   name,
                   "' is written by both '",
                   it->second->name(),
                   "' and '",
                   solver->name(),
                   "'. Every buffer is written by one solver of the sequence only; give each "
                   "solver a root compute of its own computes.");
    }
}

void
SolverSequence::computeBuffer()
{
  // the relaxation times of a lattice Boltzmann child hold for one lattice time unit, the step
  // over its substeps: the step must not change
  if (_has_lbm)
  {
    const auto dt = _tensor_problem.dt();
    if (_lattice_dt == 0.0)
      _lattice_dt = dt;
    else if (!MooseUtils::relativeFuzzyEqual(dt, _lattice_dt))
      mooseError("The time step changed from ",
                 _lattice_dt,
                 " to ",
                 dt,
                 ", but the lattice Boltzmann solver of the sequence needs a fixed time step: "
                 "its lattice time unit (the time step over its substeps) sets the physical "
                 "viscosity of its relaxation times.");
  }

  _iterations = 0;
  _is_converged = true;
  for (const auto i : index_range(_solvers))
  {
    auto & solver = *_solvers[i];

    // every child spans the whole step from its start
    _tensor_problem.subTime() = _tensor_problem.timeOld();
    solver.computeBuffer();

    if (const auto * iterative = dynamic_cast<const IterativeTensorSolverInterface *>(&solver))
    {
      _iterations = std::max(_iterations, iterative->getIterations());
      _is_converged = _is_converged && iterative->isConverged();
    }

    // a failed child ends the step: MOOSE retries it with a smaller dt, but cannot rewind the
    // children before it
    if (solver.failed())
    {
      if (i > 0)
        solver.mooseError("This solver failed after the solvers before it in the sequence advanced "
                          "the step, which cannot be retried. Order the solvers so that only the "
                          "first one can fail, or prevent the failure.");
      return;
    }
  }
}
