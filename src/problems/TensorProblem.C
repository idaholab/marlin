/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "Moose.h"
#include "MooseError.h"
#include "TensorProblem.h"
#include "TensorSolver.h"
#include "UniformTensorMesh.h"

#include "TensorOperatorBase.h"
#include "GhostBC.h"
#include "PopulationBC.h"
#include "TensorOutput.h"
#include "DomainAction.h"
#include "Lattice.h"

#include "MarlinUtils.h"
#include "DependencyResolverInterface.h"
#include <algorithm>
#include <memory>

registerMooseObject("MarlinApp", TensorProblem);

InputParameters
TensorProblem::validParams()
{
  InputParameters params = FEProblem::validParams();
  params.addClassDescription("The Marlin problem: holds the tensor buffers, computes, solver, "
                             "outputs and lattice, and runs "
                             "them.");
  params.set<bool>("skip_nl_system_check") = true;
  params.addParam<bool>("print_debug_output", false, "Show Tensor specific debug outputs");
  params.addParam<TensorInputBufferName>(
      "binary_media",
      "Integer tensor buffer defining solid/fluid regions for complex geometries. "
      "Values: 0 = solid (closed cell, no flow), 1 = fluid (open cell, flow allowed). "
      "Internal solid boundaries must use 'boundary = wall' in boundary conditions. "
      "Domain edge boundaries (top/bottom/left/right/front/back) are specified separately.");
  params.addParam<std::vector<std::string>>("scalar_constant_names", "Scalar constant names");
  params.addParam<std::vector<Real>>("scalar_constant_values", "Scalar constant values");
  return params;
}

TensorProblem::TensorProblem(const InputParameters & parameters)
  : FEProblem(parameters),
    DomainInterface(this),
    _options(MooseTensor::floatTensorOptions()),
    _media_name(isParamValid("binary_media") ? getParam<TensorInputBufferName>("binary_media")
                                             : TensorInputBufferName()),
    _debug(getParam<bool>("print_debug_output")),
    _dim(_domain.getDim()),
    _grid_spacing(_domain.getGridSpacing()),
    _n((_domain.getGridSize())),
    _shape(_domain.getShape()),
    _solver(nullptr),
    _can_fetch_constants(true),
    _local_tensor_shape(_domain.getLocalGridSize())
{
  const auto & owned = _domain.getLocalGridSize();
  _owned_shape.assign(owned.begin(), owned.end());
  _owned_shape_q = _owned_shape;

  // get constants (for scalar constants we provide a shortcut in the problem block)
  for (const auto & [name, value] :
       getParam<std::string, Real>("scalar_constant_names", "scalar_constant_values"))
    declareConstant<Real>(name, value);

  // make sure AuxVariables are contiguous in the solution vector
  getAuxiliarySystem().sys().identify_variable_groups(false);
}

TensorProblem::~TensorProblem()
{
  // wait for outputs to be completed (otherwise resources might get freed that the output thread
  // depends on)
  for (auto & output : _outputs)
    output->waitForCompletion();
}

void
TensorProblem::init()
{
  unsigned int n_threads = libMesh::n_threads();
  if (n_threads != 1)
  {
    mooseInfo("Setting libTorch to use ", n_threads, " threads on the CPU.");
    torch::set_num_threads(n_threads);
  }

  updateLocalTensorShape();

  // initialize tensors
  for (auto pair : _tensor_buffer)
    pair.second->init();

  // compute grid dependent quantities
  gridChanged();

  // init computes (must happen before dependency update)
  for (auto & initializer : _ics)
    initializer->init();

  // init computes (must happen before dependency update)
  for (auto & cmp : _computes)
    cmp->init();

  if (_domain.isRealSpaceMode())
  {
    checkBoundaryConditions();

    // a compute reading a buffer with ghosts also reads what that buffer's boundary conditions
    // read (e.g. a c_buffer), so the dependency sort runs their writers first
    for (auto & cmp : _computes)
      for (const auto & [buffer_name, ghost_layers] : cmp->getInputGhostLayers())
        for (const auto face : make_range(2 * _dim))
          if (const auto it = _bcs.find({buffer_name, face}); ghost_layers > 0 && it != _bcs.end())
            cmp->_requested_buffers.insert(it->second->getRequestedItems().begin(),
                                           it->second->getRequestedItems().end());
  }

  // update dependencies
  if (_solver)
    _solver->updateDependencies();
  else
  {
    // dependency resolution of TensorComputes
    DependencyResolverInterface::sort(_computes);
  }

  // dependency resolution of TensorICs
  DependencyResolverInterface::sort(_ics);

  // dependency resolution of Tensor Postprocessors
  DependencyResolverInterface::sort(_pps);

  // show computes
  if (_debug)
  {
    _console << COLOR_CYAN << "Compute object execution order:\n" << COLOR_DEFAULT;
    for (auto & cmp : _computes)
    {
      _console << "  " << cmp->name() << '\n' << COLOR_YELLOW;
      for (const auto & ri : cmp->getRequestedItems())
        _console << "    <- " << ri << '\n';
      _console << COLOR_GREEN;
      for (const auto & si : cmp->getSuppliedItems())
        _console << "    -> " << si << '\n';
      _console << COLOR_DEFAULT;
    }
  }

  attachSolidMask();

  // call base class init
  FEProblem::init();

  // init outputs
  for (auto & output : _outputs)
    output->init();

  // check computes (after dependency update)
  for (auto & cmp : _computes)
    cmp->check();
  for (auto & pp : _pps)
    pp->check();

  updateDOFMap();

  // debug output
  std::string variable_mapping;
  for (const auto & [buffer_name, tuple] : _buffer_to_var)
    variable_mapping += (std::get<bool>(tuple) ? "NODAL     " : "ELEMENTAL ") + buffer_name + '\n';
  if (!variable_mapping.empty())
    mooseInfo("Direct buffer to solution vector mappings:\n", variable_mapping);

  // a face of a lattice Boltzmann grid is periodic (periodic_directions), or a population
  // boundary condition closes it
  if (_lattice_grid)
  {
    std::array<bool, 6> closed{};
    for (const auto & bc : _population_bcs)
      if (bc->isFace())
        closed[static_cast<unsigned int>(bc->face())] = true;
    for (const auto d : make_range(_dim))
      for (const bool upper : {false, true})
      {
        const auto face = domainFace(d, upper);
        if (!_domain.getPeriodicDirections()[d] && !closed[static_cast<unsigned int>(face)])
          mooseError("The ",
                     TensorBC::faceName(face),
                     " face of the lattice Boltzmann grid is neither periodic nor closed. List its "
                     "axis in [Domain] periodic_directions, or add a population boundary condition "
                     "on it under [TensorComputes/BCs].");
      }
  }
}

void
TensorProblem::execute(const ExecFlagType & exec_type)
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

    // the population boundary conditions' solid-mask setup (the wall layer, the region cells),
    // from the media the initial conditions left
    for (auto & bc : _population_bcs)
      bc->initialize();

    executeTensorOutputs(EXEC_INITIAL);
  }

  if (exec_type == EXEC_TIMESTEP_BEGIN)
  {
    // update time
    _sub_time = FEProblem::timeOld();

    // run solver
    if (_solver)
      // the solver exchanges its inputs' ghost layers before each substep and runs its computes
      // through runCompute
      _solver->computeBuffer();
    else
    {
      // a lattice Boltzmann grid without a solver (no streaming): one pass of the population
      // boundary conditions and the computes per time step, on the previous step's state
      if (_lattice_grid)
      {
        advanceBufferStates();
        applyPopulationBCs();
      }
      for (auto & cmp : _computes)
        runCompute(*cmp);
    }
  }

  if (exec_type == EXEC_TIMESTEP_END)
    // run outputs
    executeTensorOutputs(EXEC_TIMESTEP_END);

  if (exec_type == EXEC_FINAL)
    executeTensorOutputs(EXEC_FINAL);

  FEProblem::execute(exec_type);
}

void
TensorProblem::executeTensorInitialConditions()
{
  // run ICs; the solid mask follows the media as soon as its initial condition wrote it (which
  // may replace the buffer's storage), so the initial conditions after it fill the right solid
  // cells (they run after it: the lattice Boltzmann computes request the media)
  for (auto & ic : _ics)
  {
    runCompute(*ic);
    if (!_media_name.empty() && ic->getSuppliedItems().count(_media_name))
      buildSolidMask();
  }

  // compile ist of compute output tensors
  std::set<std::string> _is_output;
  for (auto & cmp : _computes)
    _is_output.insert(cmp->getSuppliedItems().begin(), cmp->getSuppliedItems().end());

  // // check for uninitialized tensors
  // for (auto & [name, t] : _tensor_buffer)
  //   if (!t.defined() && _is_output.count(name) == 0)
  //     mooseWarning(name, " is not initialized and not an output of any [Solve] compute.");
}

/// perform output tasks
void
TensorProblem::executeTensorOutputs(const ExecFlagType & exec_flag)
{
  // the state at FINAL is that of the last step, already postprocessed, copied to the CPU and
  // mapped by its TIMESTEP_END: only start the outputs that skipped that step
  if (exec_flag == EXEC_FINAL)
  {
    for (auto & output : _outputs)
      if (output->shouldRun(EXEC_FINAL))
      {
        output->waitForCompletion();
        output->startOutput();
      }
    return;
  }

  // run postprocessing before output
  for (auto & pp : _pps)
    runCompute(*pp);

  // wait for prior asynchronous activity on CPU buffers to complete
  // (this is a synchronization barrier for the threaded CPU activity)
  for (auto & output : _outputs)
    output->waitForCompletion();

  // update output time
  _output_time = _time;

  // prepare CPU buffers (this is a synchronization barrier for the GPU)
  for (const auto & pair : _tensor_buffer)
    pair.second->makeCPUCopy();

  // run direct buffer outputs (asynchronous in threads)
  for (auto & output : _outputs)
    if (output->shouldRun(exec_flag))
      output->startOutput();

  if (_options.dtype() == torch::kFloat64)
    mapBuffersToAux<double>();
  else if (_options.dtype() == torch::kFloat32)
    mapBuffersToAux<float>();
  else
    mooseError("torch::Dtype unsupported by mapBuffersToAux.");
}

void
TensorProblem::updateDOFMap()
{
  TIME_SECTION("update", 3, "Updating Tensor DOF Map", true);
  const auto & min_global = _domain.getDomainMin();

  // variable mapping
  const auto & aux = getAuxiliarySystem();
  if (!const_cast<libMesh::System &>(aux.system()).is_initialized())
    mooseError("Aux system is not initialized :(");

  auto sys_num = aux.number();
  for (auto & [buffer_name, tuple] : _buffer_to_var)
  {
    auto & [var, dofs, is_nodal] = tuple;
    if (var->isArray() || var->isVector() || var->isFV())
      mooseError("Unsupported variable type for mapping");
    auto var_num = var->number();

    auto compute_iteration_index = [this](Point p, long int n0, long int n1)
    {
      return static_cast<long int>(p(0) / _grid_spacing(0)) +
             (_dim > 1 ? static_cast<long int>(p(1) / _grid_spacing(1)) * n0 : 0) +
             (_dim > 2 ? static_cast<long int>(p(2) / _grid_spacing(2)) * n0 * n1 : 0);
    };

    if (is_nodal)
    {
      long int n0 = _n[0] + 1;
      long int n1 = _n[1] + 1;
      long int n2 = _n[2] + 1;
      dofs.resize(n0 * (_dim > 1 ? n1 : 1) * (_dim > 2 ? n2 : 1));

      // loop over nodes
      const static Point shift = _grid_spacing / 2.0 - min_global;
      for (const auto & node : _mesh.getMesh().node_ptr_range())
      {
        const auto dof_index = node->dof_number(sys_num, var_num, 0);
        const auto iteration_index = compute_iteration_index(*node + shift, n0, n1);
        dofs[iteration_index] = dof_index;
      }
    }
    else
    {
      long int n0 = _n[0];
      long int n1 = _n[1];
      long int n2 = _n[2];
      dofs.resize(n0 * n1 * n2);

      // loop over elements
      const static Point shift = -min_global;
      for (const auto & elem : _mesh.getMesh().element_ptr_range())
      {
        const auto dof_index = elem->dof_number(sys_num, var_num, 0);
        const auto iteration_index =
            compute_iteration_index(elem->vertex_average() + shift, n0, n1);
        dofs[iteration_index] = dof_index;
      }
    }
  }
}

template <typename FLOAT_TYPE>
void
TensorProblem::mapBuffersToAux()
{
  // nothing to map?
  if (_buffer_to_var.empty())
    return;

  TIME_SECTION("update", 3, "Mapping Tensor buffers to Variables", true);

  auto * current_solution = &getAuxiliarySystem().solution();
  auto * solution_vector = dynamic_cast<PetscVector<Number> *>(current_solution);
  if (!solution_vector)
    mooseError(
        "Cannot map directly to the solution vector because NumericVector is not a PetscVector!");

  auto value = solution_vector->get_array();

  // const monomial variables
  for (const auto & [buffer_name, tuple] : _buffer_to_var)
  {
    const auto & [var, dofs, is_nodal] = tuple;
    libmesh_ignore(var);
    const long int n0 = is_nodal ? _n[0] + 1 : _n[0];
    const long int n1 = is_nodal ? _n[1] + 1 : _n[1];
    const long int n2 = is_nodal ? _n[2] + 1 : _n[2];

    // TODO: better design that works for NEML2 tensors as well
    const auto buffer = getRawCPUBuffer(buffer_name);
    if (buffer.sizes().size() != _dim)
      mooseError("Buffer '",
                 buffer_name,
                 "' is not a scalar tensor field and is not yet supported for AuxVariable mapping");
    std::size_t idx = 0;
    switch (_dim)
    {
      {
        case 1:
          const auto b = buffer.template accessor<FLOAT_TYPE, 1>();
          for (const auto i : make_range(n0))
            value[dofs[idx++]] = b[i % _n[0]];
          break;
      }
      case 2:
      {
        const auto b = buffer.template accessor<FLOAT_TYPE, 2>();
        for (const auto j : make_range(n1))
          for (const auto i : make_range(n0))
            value[dofs[idx++]] = b[i % _n[0]][j % _n[1]];
        break;
      }
      case 3:
      {
        const auto b = buffer.template accessor<FLOAT_TYPE, 3>();
        for (const auto k : make_range(n2))
          for (const auto j : make_range(n1))
            for (const auto i : make_range(n0))
              value[dofs[idx++]] = b[i % _n[0]][j % _n[1]][k % _n[2]];
        break;
      }
      default:
        mooseError("Unsupported dimension");
    }
  }

  solution_vector->restore_array();
  getAuxiliarySystem().sys().update();
}

template <typename FLOAT_TYPE>
void
TensorProblem::mapAuxToBuffers()
{
  // nothing to map?
  if (_var_to_buffer.empty())
    return;

  TIME_SECTION("update", 3, "Mapping Variables to Tensor buffers", true);

  const auto * current_solution = &getAuxiliarySystem().solution();
  const auto * solution_vector = dynamic_cast<const PetscVector<Number> *>(current_solution);
  if (!solution_vector)
    mooseError(
        "Cannot map directly to the solution vector because NumericVector is not a PetscVector!");

  const auto value = solution_vector->get_array_read();

  // const monomial variables
  for (const auto & [buffer_name, tuple] : _var_to_buffer)
  {
    const auto & [var, dofs, is_nodal] = tuple;
    libmesh_ignore(var);
    const auto buffer = getBufferBase(buffer_name).getRawCPUTensor();
    std::size_t idx = 0;
    switch (_dim)
    {
      {
        case 1:
          auto b = buffer.template accessor<FLOAT_TYPE, 1>();
          for (const auto i : make_range(_n[0]))
            b[i % _n[0]] = value[dofs[idx++]];
          break;
      }
      case 2:
      {
        auto b = buffer.template accessor<FLOAT_TYPE, 2>();
        for (const auto j : make_range(_n[1]))
        {
          for (const auto i : make_range(_n[0]))
            b[i % _n[0]][j % _n[1]] = value[dofs[idx++]];
          if (is_nodal)
            idx++;
        }
        break;
      }
      case 3:
      {
        auto b = buffer.template accessor<FLOAT_TYPE, 3>();
        for (const auto k : make_range(_n[2]))
        {
          for (const auto j : make_range(_n[1]))
          {
            for (const auto i : make_range(_n[0]))
              b[i % _n[0]][j % _n[1]][k % _n[2]] = value[dofs[idx++]];
            if (is_nodal)
              idx++;
          }
          if (is_nodal)
            idx += _n[0] + 1;
        }
        break;
      }
      default:
        mooseError("Unsupported dimension");
    }
  }
}

void
TensorProblem::advanceState()
{
  FEProblem::advanceState();

  // MOOSE calls this at the start of every time step; at the first one the buffers hold only the
  // initial conditions, so there is no history to push yet
  if (timeStep() <= 1)
    return;

  advanceBufferStates();
}

void
TensorProblem::applyPopulationBCs()
{
  for (auto & bc : _population_bcs)
    runCompute(*bc);
}

void
TensorProblem::advanceBufferStates()
{
  std::set<std::string> all;
  for (const auto & pair : _tensor_buffer)
    all.insert(pair.first);
  advanceBufferStates(all);
}

void
TensorProblem::advanceBufferStates(const std::set<std::string> & buffers)
{
  // move buffers in time
  std::size_t total_max = 0;
  for (const auto & name : buffers)
    total_max = std::max(total_max, getBufferBase(name).advanceState());

  // move dt in time (UGH, we need the _substep_dt!!!!)
  if (_old_dt.size() < total_max)
    _old_dt.push_back(0.0);
  if (!_old_dt.empty())
  {
    for (std::size_t i = _old_dt.size() - 1; i > 0; --i)
      _old_dt[i] = _old_dt[i - 1];
    _old_dt[0] = _dt;
  }
}

void
TensorProblem::saveBufferStates(const std::set<std::string> & buffers)
{
  for (const auto & name : buffers)
    getBufferBase(name).saveState();
  _saved_t_total = _t_total;
}

void
TensorProblem::restoreBufferStates(const std::set<std::string> & buffers)
{
  for (const auto & name : buffers)
    getBufferBase(name).restoreState();
  _t_total = _saved_t_total;
}

void
TensorProblem::clearSavedBufferStates(const std::set<std::string> & buffers)
{
  for (const auto & name : buffers)
    getBufferBase(name).clearSavedState();
}

void
TensorProblem::updateLocalTensorShape()
{
  const auto & owned = _domain.getLocalGridSize();
  for (const auto d : {0u, 1u, 2u})
    _local_tensor_shape[d] = owned[d] + 2 * static_cast<int64_t>(_max_ghost_layers);
}

void
TensorProblem::gridChanged()
{
  updateLocalTensorShape();
  // _domain.gridChanged();
}

void
TensorProblem::addTensorBuffer(const std::string & buffer_type,
                               const std::string & buffer_name,
                               InputParameters & parameters)
{
  if (_domain.isRealSpaceMode() && parameters.get<bool>("reciprocal"))
    mooseError("Reciprocal space tensors are not supported in REAL_SPACE parallel mode.");

  // add buffer
  if (_tensor_buffer.find(buffer_name) != _tensor_buffer.end())
    mooseError("TensorBuffer '", buffer_name, "' already exists in the system");

  // Add a pointer to the TensorProblem and the Domain
  parameters.addPrivateParam<TensorProblem *>("_tensor_problem", this);
  // parameters.addPrivateParam<const DomainAction *>("_domain", &_domain);

  // Create the object
  auto tensor_buffer = _factory.create<TensorBufferBase>(buffer_type, buffer_name, parameters, 0);
  logAdd("TensorBufferBase", buffer_name, buffer_type, parameters);

  _tensor_buffer.try_emplace(buffer_name, tensor_buffer);

  // a buffer of lattice Boltzmann populations makes the grid a lattice Boltzmann grid
  const auto & value_dims = parameters.isParamValid("value_dimensions")
                                ? parameters.get<std::vector<std::string>>("value_dimensions")
                                : std::vector<std::string>{};
  if (std::find(value_dims.begin(), value_dims.end(), "Q") != value_dims.end())
  {
    // its faces are periodic along the domain's periodic_directions, and closed by the population
    // boundary conditions of [TensorComputes/BCs] on the others
    _lattice_grid = true;
    _population_buffers.insert(buffer_name);
  }

  // store variable mapping
  const auto & var_names = parameters.get<std::vector<AuxVariableName>>("map_to_aux_variable");
  if (!var_names.empty())
  {
    const auto & aux = getAuxiliarySystem();
    const auto var_name = var_names[0];
    if (!aux.hasVariable(var_name))
      mooseError("AuxVariable '", var_name, "' does not exist in the system.");

    bool is_nodal;
    const auto & var = aux.getVariable(0, var_name);
    const auto & fe_type = var.feType();
    if (fe_type.order == FIRST && fe_type.family == LAGRANGE)
      is_nodal = true;
    else if (fe_type.order == CONSTANT && fe_type.family == MONOMIAL)
      is_nodal = false;
    else
      mooseError("Only first order lagrange and constant monomial variables are supported for "
                 "direct transfer. Try using the ProjectTensorAux kernel to transfer buffers to "
                 "variables of any other type.");

    _buffer_to_var[buffer_name] = std::make_tuple(&var, std::vector<std::size_t>{}, is_nodal);

    // call this to mark the CPU copy as requested
    getRawCPUBuffer(buffer_name);
  }
}

void
TensorProblem::addTensorComputeSolve(const std::string & compute_type,
                                     const std::string & compute_name,
                                     InputParameters & parameters)
{
  addTensorCompute(compute_type, compute_name, parameters, _computes);
}

void
TensorProblem::addTensorComputeInitialize(const std::string & compute_type,
                                          const std::string & compute_name,
                                          InputParameters & parameters)
{
  addTensorCompute(compute_type, compute_name, parameters, _ics);
}

void
TensorProblem::addLattice(const std::string & lattice_type,
                          const std::string & name,
                          InputParameters & parameters)
{
  if (_lattice)
    mooseError("A problem can only have one lattice; '", name, "' is the second.");
  _lattice = _factory.create<Lattice>(lattice_type, name, parameters, 0);
  logAdd("Lattice", name, lattice_type, parameters);

  // Q, the trailing axis of the distribution buffers (read by the computes' constructors)
  _owned_shape_q.push_back(_lattice->_q);

  // every buffer carries one halo layer, in serial too, whichever computes read neighbors: the
  // lattice Boltzmann computes address their owned cells at offset _lattice_ghost_radius
  if (!_domain.isRealSpaceMode())
    mooseError("A [Lattice] needs `parallel_mode = REAL_SPACE` in [Domain] (its buffers carry a "
               "halo).");
  _lattice_ghost_radius = 1;
  _max_ghost_layers = std::max(_max_ghost_layers, _lattice_ghost_radius);
  updateLocalTensorShape();
}

const Lattice &
TensorProblem::getLattice() const
{
  if (!_lattice)
    mooseError("No lattice is declared; add one in a [Lattice] block.");
  return *_lattice;
}

void
TensorProblem::attachSolidMask()
{
  if (_media_name.empty())
    return;
  const auto ghost = getMaxGhostLayer();
  const auto & media = getBuffer(_media_name, ghost);
  _solid_mask.attach(media, ownedView(media, _dim, ghost));
  // the media is geometry with no boundary condition: its halo comes from the neighboring ranks
  // and periodic images, and the nearest owned cell beyond a non-periodic domain face (face data
  // along every axis)
  exchangeGhostLayers(_media_name, ghost, int(_dim));
}

void
TensorProblem::buildSolidMask()
{
  if (_media_name.empty())
    return;
  // an initial condition may have replaced the media buffer's storage
  const auto ghost = getMaxGhostLayer();
  const auto & media = getBuffer(_media_name, ghost);
  _solid_mask.attach(media, ownedView(media, _dim, ghost));
  // and the halo of the media the initial conditions wrote (see attachSolidMask)
  exchangeGhostLayers(_media_name, ghost, int(_dim));
  _solid_mask.build();
}

void
TensorProblem::addTensorComputePostprocess(const std::string & compute_name,
                                           const std::string & name,
                                           InputParameters & parameters)
{
  addTensorCompute(compute_name, name, parameters, _pps);
}

void
TensorProblem::addTensorComputeBC(const std::string & compute_name,
                                  const std::string & name,
                                  InputParameters & parameters)
{
  TensorComputeList created;
  addTensorCompute(compute_name, name, parameters, created);

  // a lattice Boltzmann boundary condition rewrites the distributions on its face after streaming
  if (const auto population_bc = std::dynamic_pointer_cast<PopulationBC>(created.front()))
  {
    _population_bcs.push_back(population_bc);
    return;
  }

  // any other one fills the ghost cells of its buffer on its face
  const auto bc = std::dynamic_pointer_cast<GhostBC>(created.front());
  if (!bc)
    mooseError(
        "'", name, "' (", compute_name, ") in [TensorComputes/BCs] is not a boundary condition.");

  const std::pair<std::string, unsigned int> key{bc->getBufferName(),
                                                 static_cast<unsigned int>(bc->getFace())};
  if (!_bcs.emplace(key, bc).second)
    mooseError("Boundary conditions '",
               _bcs[key]->name(),
               "' and '",
               name,
               "' both act on buffer '",
               key.first,
               "' on the same face.");
}

void
TensorProblem::addTensorCompute(const std::string & compute_type,
                                const std::string & compute_name,
                                InputParameters & parameters,
                                TensorComputeList & list)
{
  // Add a pointer to the TensorProblem and the Domain
  parameters.addPrivateParam<TensorProblem *>("_tensor_problem", this);
  parameters.addPrivateParam<const DomainAction *>("_domain", &_domain);

  // Create the object
  auto compute_object =
      _factory.create<TensorOperatorBase>(compute_type, compute_name, parameters, 0);
  logAdd("TensorOperatorBase", compute_name, compute_type, parameters);
  list.push_back(compute_object);
}

void
TensorProblem::addTensorOutput(const std::string & output_type,
                               const std::string & output_name,
                               InputParameters & parameters)
{
  // Add a pointer to the TensorProblem and the Domain
  parameters.addPrivateParam<TensorProblem *>("_tensor_problem", this);
  parameters.addPrivateParam<const DomainAction *>("_domain", &_domain);

  // Create the object
  auto output_object = _factory.create<TensorOutput>(output_type, output_name, parameters, 0);
  logAdd("TensorOutput", output_name, output_type, parameters);
  _outputs.push_back(output_object);
}

void
TensorProblem::checkBoundaryConditions() const
{
  // on a lattice Boltzmann grid the population boundary conditions close a face for the
  // populations (value dimension Q), and the isotropic stencils pad their input's ghosts there
  // themselves; any other compute reading a buffer's ghosts reads what its boundary conditions
  // fill, as on any grid
  std::set<std::string> needs_bcs;
  for (const auto & cmp : _computes)
  {
    const auto padded = cmp->selfPaddedInputs();
    for (const auto & [buffer_name, ghost_layers] : cmp->getInputGhostLayers())
      if (ghost_layers > 0 && !padded.count(buffer_name) && !_population_buffers.count(buffer_name))
        needs_bcs.insert(buffer_name);
  }

  const auto & periodic = _domain.getPeriodicDirections();
  for (const auto & [buffer_name, ghost_layers] : _buffer_ghost_layers)
    for (const auto d : make_range(_dim))
      for (const auto face : {2 * d, 2 * d + 1})
        if (ghost_layers > 0 && !periodic[d] && !_bcs.count({buffer_name, face}) &&
            (!populationFace(buffer_name, face) || needs_bcs.count(buffer_name)))
          mooseError("Buffer '",
                     buffer_name,
                     "' is read with ghost layers but has no boundary condition on the ",
                     TensorBC::faceName(DomainFace(face)),
                     " face. Add one under [TensorComputes/BCs].");

  // buffers a boundary condition reads (e.g. c_buffer) must be written by some compute
  std::set<std::string> supplied;
  for (const auto & list : {&_ics, &_computes})
    for (const auto & cmp : *list)
      supplied.insert(cmp->getSuppliedItems().begin(), cmp->getSuppliedItems().end());
  for (const auto & [_, bc] : _bcs)
    for (const auto & name : bc->getRequestedItems())
      if (!supplied.count(name))
        mooseError("Buffer '",
                   name,
                   "', read by boundary condition '",
                   bc->name(),
                   "', is not written by any compute or initial condition.");

  for (const auto & [key, bc] : _bcs)
    if (!_buffer_ghost_layers.count(key.first) || _buffer_ghost_layers.at(key.first) == 0)
      bc->paramError("buffer",
                     "Buffer '",
                     key.first,
                     "' is not read with ghost layers by any compute, so this boundary "
                     "condition has no effect.");

  // the deepest ghost layer a compute reads must have a mirror among the owned cells, and the
  // boundary condition must be able to fill it
  const auto owned = _domain.getLocalGridSize();
  for (const auto & [key, bc] : _bcs)
  {
    const auto ghost_layers = _buffer_ghost_layers.at(key.first);
    const auto d = bc->faceDim();
    if (int64_t(ghost_layers) > int64_t(owned[d]))
      bc->paramError("buffer",
                     "Buffer '",
                     key.first,
                     "' is read with ",
                     ghost_layers,
                     " ghost layers, but this rank owns only ",
                     owned[d],
                     " cells normal to the ",
                     TensorBC::faceName(DomainFace(key.second)),
                     " face. Use a finer grid or fewer ranks along that axis.");
    bc->checkGhostLayers(ghost_layers, _domain.getGridSpacing()(d));
  }

  // along a periodic axis the ghost layers come from the neighboring rank's owned cells (or this
  // rank's own, without a split), which must be at least as many
  for (const auto & [buffer_name, ghost_layers] : _buffer_ghost_layers)
    for (const auto d : make_range(_dim))
      if (periodic[d] && int64_t(ghost_layers) > int64_t(owned[d]))
        mooseError("Buffer '",
                   buffer_name,
                   "' is read with ",
                   ghost_layers,
                   " ghost layers, but this rank owns only ",
                   owned[d],
                   " cells along the periodic ",
                   "xyz"[d],
                   " axis. Use a finer grid or fewer ranks along that axis.");
}

bool
TensorProblem::populationFace(const std::string & buffer_name, unsigned int face) const
{
  return _lattice_grid && !_bcs.count({buffer_name, face});
}

void
TensorProblem::fillBoundaryGhosts(const std::string & buffer_name,
                                  torch::Tensor & tensor,
                                  unsigned int d,
                                  bool lower,
                                  unsigned int ghost_layers,
                                  int64_t halo,
                                  int64_t owned_extent)
{
  const unsigned int face = 2 * d + (lower ? 0u : 1u);
  if (populationFace(buffer_name, face))
    return;
  const auto it = _bcs.find({buffer_name, face});
  if (it == _bcs.end())
    mooseError("No boundary condition for buffer '", buffer_name, "' on a non-periodic face.");
  it->second->fillGhostCells(tensor, ghost_layers, halo, owned_extent, _domain.getGridSpacing()(d));
}

void
TensorProblem::beginFixedBoundaryData(Real time_offset)
{
  _boundary_time_offset = time_offset;
  // collective: every rank prepares every boundary condition, in the same order
  for (const auto & [key, bc] : _bcs)
    bc->prepareFaceData();
  _boundary_data_fixed = true;
}

void
TensorProblem::endFixedBoundaryData()
{
  _boundary_time_offset = 0.0;
  _boundary_data_fixed = false;
}

void
TensorProblem::exchangeGhostLayers(const std::string & buffer_name,
                                   unsigned int ghost_layers,
                                   int face_axis)
{
  if (ghost_layers == 0)
    return;

  if (!_domain.isRealSpaceMode())
    mooseError("Ghost exchange is only supported in REAL_SPACE parallel mode.");

  if (ghost_layers > _max_ghost_layers)
    mooseError("Requested ghost layers (",
               ghost_layers,
               ") exceed allocated halo width (",
               _max_ghost_layers,
               ").");

  // the boundary conditions' face data first, on every rank (the exchange is collective, and
  // only the ranks on a face fill its ghost cells below)
  if (face_axis < 0 && !_boundary_data_fixed)
    for (const auto & [key, bc] : _bcs)
      if (key.first == buffer_name)
        bc->prepareFaceData();

  auto & base = getBufferBase(buffer_name);
  auto * tensor_buffer = dynamic_cast<TensorBuffer<torch::Tensor> *>(&base);
  if (!tensor_buffer)
    mooseError("Ghost exchange supports torch::Tensor buffers only (buffer '", buffer_name, "').");

  auto & tensor = tensor_buffer->getTensor();
  const auto mpi_type = _domain.getMPIType(tensor.scalar_type());
  const auto partitions = _domain.getRealSpacePartitions();
  const auto index = _domain.getRealSpaceIndex();
  const auto periodic = _domain.getPeriodicDirections();
  const auto owned = _domain.getLocalGridSize();

  for (unsigned int d = 0; d < _dim; ++d)
    if (ghost_layers > static_cast<unsigned int>(owned[d]))
      mooseError("Requested ghost layers (",
                 ghost_layers,
                 ") exceed owned extent (",
                 owned[d],
                 ") in direction ",
                 d,
                 ".");

  const bool use_device_ptrs = _domain.gpuAwareMPI();
  const auto device_options = tensor.options();
  const auto cpu_options = tensor.options().device(torch::kCPU);

  const auto toRank = [&](unsigned int ix, unsigned int iy, unsigned int iz)
  { return static_cast<int>(ix + partitions[0] * (iy + partitions[1] * iz)); };

  const int64_t halo = static_cast<int64_t>(_max_ghost_layers);

  // ghost cells on a non-periodic boundary: from the boundary condition, or, for face data (a
  // boundary condition's c_buffer), the nearest owned layer
  const auto fill_boundary = [&](unsigned int d, bool lower)
  {
    if (face_axis < 0)
      fillBoundaryGhosts(buffer_name, tensor, d, lower, ghost_layers, halo, owned[d]);
    else
      tensor.narrow(d, lower ? halo - ghost_layers : halo + owned[d], ghost_layers)
          .copy_(tensor.narrow(d, lower ? halo : halo + owned[d] - 1, 1));
  };

  for (unsigned int d = 0; d < _dim; ++d)
  {
    // face data is only read on the face, so its halo is needed along the other axes only
    if (int(d) == face_axis)
      continue;
    const unsigned int part = partitions[d];
    if (part == 1)
    {
      if (periodic[d])
      {
        if (halo >= static_cast<int64_t>(ghost_layers))
        {
          const auto owned_width = owned[d];
          auto wrap_upper = tensor.narrow(d, halo, ghost_layers);
          auto wrap_lower = tensor.narrow(d, halo + owned_width - ghost_layers, ghost_layers);
          tensor.narrow(d, halo - ghost_layers, ghost_layers).copy_(wrap_lower);
          tensor.narrow(d, halo + owned_width, ghost_layers).copy_(wrap_upper);
        }
      }
      else
      {
        fill_boundary(d, /*lower=*/true);
        fill_boundary(d, /*lower=*/false);
      }
      continue;
    }

    const bool has_lower = index[d] > 0;
    const bool has_upper = (index[d] + 1) < part;

    struct NeighborExchange
    {
      int neighbor_rank;
      bool lower;
      torch::Tensor send_buf;
      torch::Tensor recv_buf;
      torch::Tensor recv_view;
      int send_tag;
      int recv_tag;
    };

    std::vector<NeighborExchange> exchanges;
    exchanges.reserve(2);

    auto prepare_neighbor = [&](bool lower)
    {
      std::array<unsigned int, 3> neighbor = index;
      if (lower)
      {
        if (has_lower)
          neighbor[d] = index[d] - 1;
        else if (periodic[d])
          neighbor[d] = part - 1;
        else
        {
          fill_boundary(d, /*lower=*/true);
          return;
        }
      }
      else
      {
        if (has_upper)
          neighbor[d] = index[d] + 1;
        else if (periodic[d])
          neighbor[d] = 0;
        else
        {
          fill_boundary(d, /*lower=*/false);
          return;
        }
      }

      const int neighbor_rank = toRank(neighbor[0], neighbor[1], neighbor[2]);
      const int64_t send_start =
          lower ? halo : halo + owned[d] - static_cast<int64_t>(ghost_layers);
      const int64_t recv_start =
          lower ? halo - static_cast<int64_t>(ghost_layers) : halo + owned[d];

      auto send_slice = tensor.narrow(d, send_start, ghost_layers).contiguous();
      auto recv_view = tensor.narrow(d, recv_start, ghost_layers);

      if (neighbor_rank == static_cast<int>(_domain.comm().rank()))
      {
        // self-wrap: copy directly, no MPI
        recv_view.copy_(send_slice);
        return;
      }

      auto send_buf = use_device_ptrs ? send_slice : send_slice.to(cpu_options);
      auto recv_buf = torch::empty_like(send_buf, use_device_ptrs ? device_options : cpu_options);

      const int send_tag = 200 + d * 2 + (lower ? 0 : 1);
      const int recv_tag = 200 + d * 2 + (lower ? 1 : 0);

      exchanges.push_back(
          {neighbor_rank, lower, send_buf, recv_buf, recv_view, send_tag, recv_tag});

      if (_domain.debug())
        mooseInfoRepeated("Ghost exchange d=",
                          d,
                          " lower=",
                          lower,
                          " me=",
                          _domain.comm().rank(),
                          " <-> ",
                          neighbor_rank,
                          " send_start=",
                          send_start,
                          " recv_start=",
                          recv_start,
                          " count=",
                          send_buf.numel());
    };

    prepare_neighbor(true);
    prepare_neighbor(false);

    if (!exchanges.empty())
    {
      std::vector<MPI_Request> reqs(2 * exchanges.size(), MPI_REQUEST_NULL);
      std::size_t idx = 0;
      // post all receives
      for (const auto & ex : exchanges)
        MPI_Irecv(ex.recv_buf.data_ptr(),
                  ex.recv_buf.numel(),
                  mpi_type,
                  ex.neighbor_rank,
                  ex.recv_tag,
                  _domain.getMPIComm(),
                  &reqs[idx++]);
      // post all sends
      for (const auto & ex : exchanges)
        MPI_Isend(ex.send_buf.data_ptr(),
                  ex.send_buf.numel(),
                  mpi_type,
                  ex.neighbor_rank,
                  ex.send_tag,
                  _domain.getMPIComm(),
                  &reqs[idx++]);

      MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);

      for (auto & ex : exchanges)
      {
        if (!use_device_ptrs)
          ex.recv_buf = ex.recv_buf.to(device_options);
        ex.recv_view.copy_(ex.recv_buf);
      }
    }
  }
}

void
TensorProblem::runCompute(TensorOperatorBase & compute)
{
  exchangeInputGhostLayers(compute);
  compute.computeBuffer();
}

void
TensorProblem::exchangeInputGhostLayers(const TensorOperatorBase & compute)
{
  for (const auto & [buffer_name, ghost] : compute.getInputGhostLayers())
    if (ghost > 0)
      exchangeGhostLayers(buffer_name, ghost);
}

void
TensorProblem::setSolver(std::shared_ptr<TensorOperatorBase> solver,
                         const MooseTensor::Key<CreateTensorSolverAction> &)
{
  if (_solver)
    mooseError("A solver has already been set up.");

  _solver = solver;
}

TensorBufferBase &
TensorProblem::getBufferBase(const std::string & buffer_name)
{
  auto it = _tensor_buffer.find(buffer_name);
  if (it == _tensor_buffer.end())
    mooseError("TensorBuffer '", buffer_name, " does not exist in the system.");
  return *it->second.get();
}

unsigned int
TensorProblem::getBufferGhostLayers(const std::string & buffer_name) const
{
  const auto it = _buffer_ghost_layers.find(buffer_name);
  return it == _buffer_ghost_layers.end() ? 0 : it->second;
}

void
TensorProblem::registerGhostLayerRequest(const std::string & buffer_name, unsigned int ghost_layers)
{
  auto & current = _buffer_ghost_layers[buffer_name];
  if (ghost_layers > current)
  {
    current = ghost_layers;
    if (ghost_layers > _max_ghost_layers)
    {
      _max_ghost_layers = ghost_layers;
      updateLocalTensorShape();
    }
  }
}

const torch::Tensor &
TensorProblem::getRawBuffer(const std::string & buffer_name)
{
  return getBufferBase(buffer_name).getRawTensor();
}

const torch::Tensor &
TensorProblem::getRawCPUBuffer(const std::string & buffer_name)
{
  return getBufferBase(buffer_name).getRawCPUTensor();
}

std::vector<int64_t>
TensorProblem::getLocalTensorShape(const std::vector<int64_t> & extra_dims) const
{
  std::vector<int64_t> dims(_dim);
  for (const auto d : make_range(_dim))
    dims[d] = _local_tensor_shape[d];
  dims.insert(dims.end(), extra_dims.begin(), extra_dims.end());
  return dims;
}

TensorProblem &
TensorProblem::cast(MooseObject * moose_object, Problem & problem)
{
  if (auto tensor_problem = dynamic_cast<TensorProblem *>(&problem); tensor_problem)
    return *tensor_problem;
  moose_object->mooseError("Object requires a TensorProblem.");
}
