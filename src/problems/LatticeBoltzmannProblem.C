/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LatticeBoltzmannProblem.h"
#include "Lattice.h"

#include "TensorSolver.h"
#include "TensorOperatorBase.h"
#include "TensorOutput.h"
#include "DomainAction.h"

#include "MarlinUtils.h"
#include "DependencyResolverInterface.h"

#include "Executioner.h"

registerMooseObject("MarlinApp", LatticeBoltzmannProblem);

InputParameters
LatticeBoltzmannProblem::validParams()
{
  InputParameters params = TensorProblem::validParams();
  params.addParam<TensorInputBufferName>(
      "residual_tensor",
      "Tensor buffer used to monitor convergence (e.g. speed, density, order parameter). "
      "When provided, residual is computed every log_interval substeps as the relative "
      "change in the L1 norm of this field.");
  params.addParam<unsigned int>("substeps", 1, "Number of LBM iterations for every MOOSE timestep");
  params.addParam<unsigned int>("log_interval", 1, "Interval for logging LBM substep information");
  params.addParam<Real>("tolerance", 1.0e-10, "LBM convergence tolerance");
  params.addClassDescription("Problem object to enable solving lattice Boltzmann problems");

  return params;
}

LatticeBoltzmannProblem::LatticeBoltzmannProblem(const InputParameters & parameters)
  : TensorProblem(parameters),
    _is_residual_compute(isParamValid("residual_tensor")),
    _lbm_substeps(getParam<unsigned int>("substeps")),
    _log_interval(getParam<unsigned int>("log_interval")),
    _tolerance(getParam<Real>("tolerance"))
{
  // LBM handles non-periodic domain faces with its own [TensorComputes/Boundary] objects
  if (_domain.isRealSpaceMode())
    for (const auto d : make_range(_domain.getDim()))
      if (!_domain.getPeriodicDirections()[d])
        mooseError("LatticeBoltzmannProblem requires every direction to be periodic with "
                   "`parallel_mode = REAL_SPACE`.");

  // in parallel every buffer carries one halo layer, whichever computes read neighbors: the LBM
  // computes address their owned cells at offset _ghost_radius
  if (_domain.comm().size() > 1)
  {
    _ghost_radius = 1;
    _max_ghost_layers = _ghost_radius;
  }

  // fix sizes
  std::vector<int64_t> shape(_domain.getLocalGridSize().begin(), _domain.getLocalGridSize().end());
  if (shape.size() < 3)
    shape.push_back(1);
  for (const auto i : index_range(shape))
  {
    _shape_extended.push_back(shape[i]);
    _shape_extended_to_q.push_back(shape[i]);
  }
}

void
LatticeBoltzmannProblem::init()
{
  TensorProblem::init();

  // dependency resolution of boundary conditions
  DependencyResolverInterface::sort(_bcs);

  // with a solver, its root compute (usually a ComputeGroup) already contains the computes it
  // needs, so running all of _computes as well would execute each of them twice per substep
  _substep_computes = _computes;
  if (_solver)
  {
    const auto & root_name = _solver->getParam<TensorComputeName>("root_compute");
    for (const auto & cmp : _computes)
      if (cmp->name() == root_name)
        _substep_computes = {cmp};
  }

  // cache reference to residual monitoring tensor
  if (_is_residual_compute)
    _residual_tensor = getBuffer(getParam<TensorInputBufferName>("residual_tensor"));
}

void
LatticeBoltzmannProblem::execute(const ExecFlagType & exec_type)
{
  if (exec_type == EXEC_INITIAL)
  {
    // check for constants
    if (_fetched_constants.size() == 1)
      mooseError(
          "Constant ", Moose::stringify(_fetched_constants), " was requested but never declared.");
    if (_fetched_constants.size() > 1)
      mooseError("Constants ",
                 Moose::stringify(_fetched_constants),
                 " were requested but never declared.");
    _can_fetch_constants = false;

    // update time
    _sub_time = FEProblem::time();

    executeTensorInitialConditions();
    buildSolidMask();

    executeTensorOutputs(EXEC_INITIAL);
  }

  if (exec_type == EXEC_TIMESTEP_BEGIN && timeStep() > 1)
    for (unsigned substep = 0; substep < _lbm_substeps; substep++)
    {
      // create old state buffers
      advanceState();

      // run solver for streaming (it reads the neighbors' old distributions)
      if (_solver)
        runCompute(*_solver);

      // run bcs
      for (auto & bc : _bcs)
        runCompute(*bc);

      // run computes
      for (auto & cmp : _substep_computes)
        runCompute(*cmp);

      if (_is_residual_compute && substep % _log_interval == 0)
      {
        computeLBMResidual();
        if (std::isnan(_convergence_residual))
        {
          _console << COLOR_RED << "Aborting at Lattice Boltzmann Substep " << substep
                   << ", Residual " << _convergence_residual << COLOR_DEFAULT << std::endl;
          getMooseApp().getExecutioner()->fixedPointSolve().failStep();
          break;
        }
        _console << COLOR_WHITE << "Lattice Boltzmann Substep " << substep << ", Residual "
                 << _convergence_residual << COLOR_DEFAULT << std::endl;
      }

      _t_total++;

      if (_convergence_residual < _tolerance)
        return;
    }

  if (exec_type == EXEC_TIMESTEP_END)
    executeTensorOutputs(EXEC_TIMESTEP_END);

  if (exec_type == EXEC_FINAL)
    executeTensorOutputs(EXEC_FINAL);

  // mapBuffersToAux();
  FEProblem::execute(exec_type);
}

void
LatticeBoltzmannProblem::computeLBMResidual()
{
  torch::Tensor owned = _residual_tensor;
  for (unsigned int d = 0; d < _dim; d++)
    owned = owned.narrow(d, _ghost_radius, _shape_extended[d]);

  if (_residual_tensor_previous.numel() == 0)
  {
    _residual_tensor_previous = owned.clone();
    _convergence_residual = 1.0;
    return;
  }

  // both sums in one device-to-host transfer and one reduction
  const auto current = owned.sum();
  _residual_tensor_previous.sub_(owned).abs_();
  const auto sums_cpu =
      torch::stack({current, _residual_tensor_previous.sum()}).to(torch::kCPU).to(torch::kFloat64);
  std::vector<Real> sums{sums_cpu[0].item<Real>(), sums_cpu[1].item<Real>()};
  _domain.comm().sum(sums);
  const Real sum_current = sums[0];
  const Real sum_diff = sums[1];

  _convergence_residual = (sum_current == 0 || sum_diff == 0) ? 1.0 : sum_diff / sum_current;

  _residual_tensor_previous.copy_(owned);
}

void
LatticeBoltzmannProblem::latticeAdded()
{
  // Q, the trailing axis of the distribution buffers (read by the computes' constructors)
  _shape_extended_to_q.push_back(getLattice()._q);
}

void
LatticeBoltzmannProblem::addTensorBoundaryCondition(const std::string & compute_type,
                                                    const std::string & name,
                                                    InputParameters & parameters)
{
  addTensorCompute(compute_type, name, parameters, _bcs);
}
