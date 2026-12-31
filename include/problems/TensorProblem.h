/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "FEProblem.h"
#include "DomainInterface.h"
#include "InputParameters.h"
#include "MarlinTypes.h"
#include "MarlinUtils.h"
#include "TensorBuffer.h"

// list tensor buffer includes here
#include "PlainTensorBuffer.h"
#include "SolidMask.h"

#include "AuxiliarySystem.h"
#include "libmesh/petsc_vector.h"
#include "libmesh/print_trace.h"

#include <array>
#include <cstddef>
#include <map>
#include <list>
#include <memory>
#include <torch/torch.h>
#include <type_traits>

class UniformTensorMesh;
class TensorOperatorBase;
class GhostBC;
class PopulationBC;
class Lattice;
class TensorOutput;
class TensorSolver;
class CreateTensorSolverAction;

namespace Marlin
{
struct ConstantBase
{
  virtual ~ConstantBase() = default;
  virtual std::string getType() = 0;
};

template <typename T>
struct Constant : public ConstantBase
{
  virtual std::string getType() override { return libMesh::demangle(typeid(T).name()); }
  T _value;
};
}

/**
 * Problem that holds and runs the tensor buffers, computes, solver, outputs and lattice
 */
class TensorProblem : public FEProblem, public DomainInterface
{
public:
  static InputParameters validParams();

  TensorProblem(const InputParameters & parameters);
  ~TensorProblem() override;

  // setup stuff
  void init() override;

  // run compute objects
  void execute(const ExecFlagType & exec_type) override;

  // move tensors in time
  void advanceState() override;

  /// push every buffer's current state into its history (no MOOSE state, no first-step guard)
  void advanceBufferStates();
  /// the same, for the given buffers only: a solver that keeps its own substep history, such as
  /// lattice Boltzmann streaming, moves the history of the buffers it owns
  /// (TensorSolver::ownedBuffers()), leaving those of the other solvers alone
  void advanceBufferStates(const std::set<std::string> & buffers);

  /// keep the state and history of the given buffers, and the substep count, which
  /// restoreBufferStates() returns to: MOOSE retries a failed time step from where it started, but
  /// restores no buffer itself
  void saveBufferStates(const std::set<std::string> & buffers);
  /// return the given buffers, and the substep count, to what saveBufferStates() kept
  void restoreBufferStates(const std::set<std::string> & buffers);
  /// drop the copies saveBufferStates() kept
  void clearSavedBufferStates(const std::set<std::string> & buffers);

  // recompute quantities on grid size change
  virtual void gridChanged();

  virtual void addTensorBuffer(const std::string & buffer_type,
                               const std::string & buffer_name,
                               InputParameters & parameters);

  template <typename T>
  std::shared_ptr<TensorBuffer<T>> addTensorBuffer(const std::string & buffer_name);

  virtual void addTensorComputeInitialize(const std::string & compute_name,
                                          const std::string & name,
                                          InputParameters & parameters);
  virtual void addTensorComputeSolve(const std::string & compute_name,
                                     const std::string & name,
                                     InputParameters & parameters);
  virtual void addTensorComputePostprocess(const std::string & compute_name,
                                           const std::string & name,
                                           InputParameters & parameters);
  virtual void addTensorComputeBC(const std::string & compute_name,
                                  const std::string & name,
                                  InputParameters & parameters);

  virtual void addTensorOutput(const std::string & output_name,
                               const std::string & name,
                               InputParameters & parameters);

  /// check if a tensor buffer with the given type exists
  template <typename T>
  bool hasBuffer(const std::string & buffer_name);

  /// returns the current state of the tensor
  template <typename T = torch::Tensor>
  T & getBuffer(const std::string & buffer_name, unsigned int ghost_layers = 0);

  /// requests a tensor regardless of type
  TensorBufferBase & getBufferBase(const std::string & buffer_name);
  void registerGhostLayerRequest(const std::string & buffer_name, unsigned int ghost_layers);

  /// return the old states of the tensor
  template <typename T = torch::Tensor>
  const std::vector<T> & getBufferOld(const std::string & buffer_name,
                                      unsigned int max_states,
                                      unsigned int ghost_layers = 0);

  /// returns a reference to a raw torch::Tensor view of buffer_name
  const torch::Tensor & getRawBuffer(const std::string & buffer_name);

  /// returns a reference to a copy of buffer_name that is guaranteed to be contiguous and located on the CPU device
  const torch::Tensor & getRawCPUBuffer(const std::string & buffer_name);

  virtual Real & subDt() { return _sub_dt; }
  virtual Real & subTime() { return _sub_time; }
  virtual Real & outputTime() { return _output_time; }

  /// align a 1d tensor in a specific dimension
  torch::Tensor align(torch::Tensor t, unsigned int dim) const;

  /// get the domain shape (to build tensors from scratch) TODO: make sure this is local
  const torch::IntArrayRef & getShape() { return _shape; }
  unsigned int getMaxGhostLayer() const { return _max_ghost_layers; }

  /// true when the grid carries lattice Boltzmann populations (a buffer with value dimension Q);
  /// a [Lattice] alone may only provide the isotropic stencils of an FD problem
  bool latticeGrid() const { return _lattice_grid; }
  /// the halo every buffer carries once a [Lattice] is declared, at which the lattice Boltzmann
  /// computes address their owned cells (1, in serial too)
  const unsigned int & getLatticeGhostRadius() const { return _lattice_ghost_radius; }
  /// owned cells along x, y, z (1 along z in 2D)
  const std::vector<int64_t> & getOwnedShape() const { return _owned_shape; }
  /// getOwnedShape() with the lattice size Q appended (once a lattice is added)
  const std::vector<int64_t> & getOwnedShapeQ() const { return _owned_shape_q; }
  /// the number of solver substeps taken so far, over all time steps
  const int & getTotalSteps() const { return _t_total; }
  /// count one more solver substep (see getTotalSteps())
  void countSubstep() { ++_t_total; }

  /// run the population boundary conditions (lattice Boltzmann), in input order
  void applyPopulationBCs();

  /// the deepest ghost layer any compute reads of buffer_name (0 if none reads its ghosts)
  unsigned int getBufferGhostLayers(const std::string & buffer_name) const;
  std::vector<int64_t> getLocalTensorShape(const std::vector<int64_t> & extra_dims) const;

  typedef std::vector<std::shared_ptr<TensorOperatorBase>> TensorComputeList;
  const TensorComputeList & getComputes() const { return _computes; }

  template <typename T = TensorOperatorBase>
  T & getCompute(const std::string & name) const;

  typedef std::vector<std::shared_ptr<TensorOutput>> TensorOutputList;
  const TensorOutputList & getOutputs() const { return _outputs; }

  template <typename T>
  const T & getConstant(const std::string & name);

  template <typename T>
  void declareConstant(const std::string & name, const T & value);

  /// The CreateTensorSolverAction calls this to set the active solver (a TensorSolver, or a
  /// SolverSequence of them)
  void setSolver(std::shared_ptr<TensorOperatorBase> solver,
                 const MooseTensor::Key<CreateTensorSolverAction> &);

  /// get a reference to the current solver
  template <typename T>
  T & getSolver() const;
  /// the current solver (nullptr before the CreateTensorSolverAction sets it)
  TensorOperatorBase * solver() const { return _solver.get(); }

  static TensorProblem & cast(MooseObject * moose_object, Problem & problem);

  /**
   * The one way to run a compute: exchange the ghost layers it requested on each input buffer,
   * then computeBuffer(). A compute that requests no ghosts (every compute in an FFT mode, and
   * the pointwise ones in REAL_SPACE) runs directly.
   */
  void runCompute(TensorOperatorBase & compute);

  /// exchange the ghost layers compute requested on each input buffer (the first half of
  /// runCompute); the solver calls it before each of its substeps
  void exchangeInputGhostLayers(const TensorOperatorBase & compute);

  /// the lattice Boltzmann boundary conditions, in input order
  const std::vector<std::shared_ptr<PopulationBC>> & populationBCs() const
  {
    return _population_bcs;
  }

  /// add the lattice (velocity set); at most one per problem
  void addLattice(const std::string & lattice_type,
                  const std::string & name,
                  InputParameters & parameters);
  /// true if a [Lattice] is declared
  bool hasLattice() const { return _lattice != nullptr; }
  /// the lattice (an error if none is declared)
  const Lattice & getLattice() const;

  /// the solid cells of the media buffer (`binary_media`); inactive if there is none
  const SolidMask & solidMask() const { return _solid_mask; }
  /// the name of the media buffer (empty if there is none)
  const TensorInputBufferName & mediaName() const { return _media_name; }

  /// the boundary condition of buffer_name on a face (null if none)
  const GhostBC * getBoundaryCondition(const std::string & buffer_name, unsigned int face) const
  {
    const auto it = _bcs.find({buffer_name, face});
    return it == _bcs.end() ? nullptr : it->second.get();
  }

  /// fill the ghost layers of buffer_name from the neighboring ranks, periodic images and the
  /// boundary conditions. With face_axis >= 0, buffer_name is face data (a boundary condition's
  /// c along a face normal to face_axis) and only its halo along the other axes is filled: from
  /// the neighboring ranks and periodic images, and with the nearest owned value on a
  /// non-periodic boundary
  void exchangeGhostLayers(const std::string & buffer_name,
                           unsigned int ghost_layers,
                           int face_axis = -1);

  /// time at which boundary condition values are evaluated: the substep time, plus the offset
  /// an implicit solver sets for the duration of its solve (the time level of the unknown)
  Real boundaryTime() const { return _sub_time + _boundary_time_offset; }

  /// for the duration of an implicit solve, evaluate boundary values at the substep time plus
  /// time_offset and hold the boundary conditions' face data (e.g. a c_buffer's halo) fixed,
  /// so it is exchanged once here rather than on every operator application
  void beginFixedBoundaryData(Real time_offset);
  void endFixedBoundaryData();

  /// while set, boundary conditions fill their ghost cells with zero face data (the homogeneous
  /// ghost relation), so an operator applied to x gives its linear part A x directly
  void setHomogeneousBoundaryData(bool homogeneous) { _homogeneous_boundary_data = homogeneous; }
  bool homogeneousBoundaryData() const { return _homogeneous_boundary_data; }

protected:
  void updateDOFMap();
  void updateLocalTensorShape();

  template <typename FLOAT_TYPE>
  void mapBuffersToAux();

  template <typename FLOAT_TYPE>
  void mapAuxToBuffers();

  virtual void addTensorCompute(const std::string & compute_name,
                                const std::string & name,
                                InputParameters & parameters,
                                TensorComputeList & list);

  /// execute initial conditionobjects
  void executeTensorInitialConditions();

  /// fetch the media buffer (with the problem's ghost layers), exchange its ghosts and attach it
  /// to the solid mask; call once all ghost requests are registered
  void attachSolidMask();
  /// cache the solid cells; call after the initial conditions
  void buildSolidMask();

  /// perform output tasks
  void executeTensorOutputs(const ExecFlagType & exec_type);

  /// helper to get the TensorBuffer wrapper object that holds the actual tensor data
  template <typename T = torch::Tensor>
  TensorBuffer<T> & getBufferHelper(const std::string & buffer_name, unsigned int ghost_layers = 0);

  /// check that every buffer read with ghost layers has a boundary condition on each
  /// non-periodic face, and that every boundary condition acts on such a buffer
  void checkBoundaryConditions() const;

  /// true on a lattice Boltzmann grid when buffer_name has no ghost-cell boundary condition on
  /// face: the population boundary conditions close the face, and its ghost cells stay unfilled
  bool populationFace(const std::string & buffer_name, unsigned int face) const;

  /// fill ghost cells for buffer_name on a non-periodic physical domain face
  /// (direction d, lower or upper side) from its boundary condition (nothing on a population
  /// face)
  void fillBoundaryGhosts(const std::string & buffer_name,
                          torch::Tensor & tensor,
                          unsigned int d,
                          bool lower,
                          unsigned int ghost_layers,
                          int64_t halo,
                          int64_t owned_extent);

  /// tensor options
  const torch::TensorOptions _options;

  /// the lattice (velocity set), if a [Lattice] is declared
  std::shared_ptr<Lattice> _lattice;

  /// media buffer name (empty if none), and its solid cells
  const TensorInputBufferName _media_name;
  SolidMask _solid_mask;

  /// show debug ouput
  const bool _debug;

  /// substepping timestep (the solver updates this!)
  Real _sub_dt;
  /// current substep time (the solver updates this). Computes should use this trather than the MOOSE _time!
  Real _sub_time;

  /// see boundaryTime()
  Real _boundary_time_offset = 0.0;
  /// see beginFixedBoundaryData()
  bool _boundary_data_fixed = false;
  /// see setHomogeneousBoundaryData()
  bool _homogeneous_boundary_data = false;

  /// simulation time for the currently running output thread
  Real _output_time;

  /// list of TensorBuffers (i.e. tensors)
  std::map<std::string, std::shared_ptr<TensorBufferBase>> _tensor_buffer;

  /// old timesteps
  std::vector<Real> _old_dt;

  const unsigned int & _dim;

  /// grid spacing
  const RealVectorValue & _grid_spacing;

  /// global grid size
  const std::array<int64_t, 3> & _n;

  /// domain shape
  const torch::IntArrayRef & _shape;

  /// solve objects
  TensorComputeList _computes;

  /// initialization objects
  TensorComputeList _ics;

  /// postprocessing objects
  TensorComputeList _pps;

  /// boundary conditions on non-periodic real-space domain faces, by (buffer, face)
  std::map<std::pair<std::string, unsigned int>, std::shared_ptr<GhostBC>> _bcs;

  /// lattice Boltzmann boundary conditions, in input order (run after streaming)
  std::vector<std::shared_ptr<PopulationBC>> _population_bcs;

  std::vector<std::shared_ptr<TensorOutput>> _outputs;

  /// buffers to solution vector indices
  std::map<std::string, std::tuple<const MooseVariableFieldBase *, std::vector<std::size_t>, bool>>
      _buffer_to_var;
  std::map<std::string, std::tuple<const MooseVariableFieldBase *, std::vector<std::size_t>, bool>>
      _var_to_buffer;

  /// The [TensorSolver]
  std::shared_ptr<TensorOperatorBase> _solver;

  /// parameters
  std::map<std::string, std::unique_ptr<Marlin::ConstantBase>> _constants;
  std::set<std::string> _fetched_constants;
  std::list<Real> _literal_constants;
  bool _can_fetch_constants;
  unsigned int _max_ghost_layers = 0;
  std::map<std::string, unsigned int> _buffer_ghost_layers;
  std::array<int64_t, 3> _local_tensor_shape{{0, 0, 0}};

  /// see latticeGrid() and getLatticeGhostRadius()
  bool _lattice_grid = false;
  /// the buffers of lattice Boltzmann populations (value dimension Q)
  std::set<std::string> _population_buffers;
  unsigned int _lattice_ghost_radius = 0;

  /// see getOwnedShape() and getOwnedShapeQ()
  std::vector<int64_t> _owned_shape;
  std::vector<int64_t> _owned_shape_q;

  /// see getTotalSteps()
  int _t_total = 0;
  /// the substep count saveBufferStates() kept
  int _saved_t_total = 0;

private:
  std::list<InputParameters> _buffer_params;
};

template <typename T>
T &
TensorProblem::getSolver() const
{
  if (_solver)
  {
    const auto specialized_solver = dynamic_cast<T *>(_solver.get());
    if (specialized_solver)
      return *specialized_solver;
    mooseError(
        "No TensorSolver supporting the requested type '", typeid(T).name(), "' has been set up.");
  }
  mooseError("No TensorSolver has been set up.");
}

template <typename T>
bool
TensorProblem::hasBuffer(const std::string & buffer_name)
{
  auto it = _tensor_buffer.find(buffer_name);
  return (it != _tensor_buffer.end() &&
          dynamic_cast<TensorBuffer<T> *>(it->second.get()) != nullptr);
}

template <typename T>
TensorBuffer<T> &
TensorProblem::getBufferHelper(const std::string & buffer_name, unsigned int ghost_layers)
{
  auto it = _tensor_buffer.find(buffer_name);

  if (it == _tensor_buffer.end())
  {
    auto added = addTensorBuffer<T>(buffer_name);
    registerGhostLayerRequest(buffer_name, ghost_layers);
    return *added;
  }
  else
  {
    auto tensor_buffer = dynamic_cast<TensorBuffer<T> *>(it->second.get());
    if (!tensor_buffer)
      mooseError("TensorBuffer '",
                 buffer_name,
                 "' of the requested type '",
                 libMesh::demangle(typeid(T).name()),
                 "' was previously declared as '",
                 it->second->type(),
                 "'.");
    registerGhostLayerRequest(buffer_name, ghost_layers);
    return *tensor_buffer;
  }
}

template <typename T>
T &
TensorProblem::getBuffer(const std::string & buffer_name, unsigned int ghost_layers)
{
  return getBufferHelper<T>(buffer_name, ghost_layers).getTensor();
}

template <typename T>
const std::vector<T> &
TensorProblem::getBufferOld(const std::string & buffer_name,
                            unsigned int max_states,
                            unsigned int ghost_layers)
{
  return getBufferHelper<T>(buffer_name, ghost_layers).getOldTensor(max_states);
}

template <typename T>
std::shared_ptr<TensorBuffer<T>>
TensorProblem::addTensorBuffer(const std::string & buffer_name)
{
  if (_debug)
    mooseInfoRepeated("Automatically adding tensor '",
                      buffer_name,
                      "' of type '",
                      libMesh::demangle(typeid(T).name()),
                      "'");

  _buffer_params.push_back(TensorBufferSpecialization<T>::type::validParams());
  auto & params = _buffer_params.back();
  params.template set<std::string>("_object_name") = buffer_name;
  params.template set<FEProblem *>("_fe_problem") = this;
  params.template set<FEProblemBase *>("_fe_problem_base") = this;
  params.template set<THREAD_ID>("_tid") = 0;
  params.template set<std::string>("_type") = "TensorBufferBase";
  params.template set<MooseApp *>("_moose_app") = &getMooseApp();
  params.template set<TensorProblem *>("_tensor_problem") = this;
  params.finalize(buffer_name);
  auto tensor_buffer = std::make_shared<typename TensorBufferSpecialization<T>::type>(params);

  _tensor_buffer.try_emplace(buffer_name, tensor_buffer);
  return tensor_buffer;
}

template <typename T>
const T &
TensorProblem::getConstant(const std::string & name)
{
  if (!_can_fetch_constants)
    mooseError("Constants must be gotten during object construction.");

  // deal with literal scalars
  if constexpr (std::is_same_v<T, Real>)
  {
    // check if we are able to convert the name into a Real
    Real real_value;
    std::istringstream ss(name);
    if (ss >> real_value && ss.eof())
    {
      _literal_constants.push_back(real_value);
      return _literal_constants.back();
    }
  }

  const auto it = _constants.find(name);
  if (it != _constants.end())
  {
    auto * t_param = dynamic_cast<Marlin::Constant<T> *>(it->second.get());
    if (t_param == nullptr)
      mooseError("Fetching constant '",
                 name,
                 "' (which is of type ",
                 it->second->getType(),
                 ") with the wrong type (",
                 libMesh::demangle(typeid(T).name()),
                 ").");
    return t_param->_value;
  }
  else
  {
    auto param = std::make_unique<Marlin::Constant<T>>();
    const auto & ref = param->_value;
    _constants[name] = std::move(param);
    _fetched_constants.insert(name);
    return ref;
  }
}

template <typename T>
void
TensorProblem::declareConstant(const std::string & name, const T & value)
{
  if (!_can_fetch_constants)
    mooseError("Constants must be declared during object construction.");

  const auto it = _constants.find(name);
  if (it != _constants.end())
  {
    auto * t_param = dynamic_cast<Marlin::Constant<T> *>(it->second.get());
    if (t_param == nullptr)
      mooseError("Declaring constant '",
                 name,
                 "' (which was already fetched as type ",
                 it->second->getType(),
                 ") with the wrong type (",
                 libMesh::demangle(typeid(T).name()),
                 ").");

    if (_fetched_constants.count(name))
    {
      // placeholder parameter created by getParameter
      t_param->_value = value;
      _fetched_constants.erase(name);
    }
    else
      mooseError("Parameter '", name, "' has already been declared.");
  }
  else
  {
    auto param = std::make_unique<Marlin::Constant<T>>();
    param->_value = value;
    _constants[name] = std::move(param);
  }
}

template <typename T>
T &
TensorProblem::getCompute(const std::string & name) const
{
  for (const auto & tcb : _computes)
    if (std::dynamic_pointer_cast<MooseObject>(tcb)->name() == name)
      if (const auto ptr = std::dynamic_pointer_cast<T>(tcb); ptr)
        return *ptr;

  mooseError(
      "No compute with name '", name, "' of type ", libMesh::demangle(typeid(T).name()), " found.");
}
