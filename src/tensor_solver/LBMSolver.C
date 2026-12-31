/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMSolver.h"
#include "TensorProblem.h"
#include "Lattice.h"
#include "PopulationBC.h"

using namespace torch::indexing;

registerMooseObject("MarlinApp", LBMSolver);

InputParameters
LBMSolver::validParams()
{
  InputParameters params = TensorSolver::validParams();
  params.addClassDescription("Lattice Boltzmann solver: every substep streams the distributions, "
                             "applies the population boundary conditions and runs the root "
                             "compute (moments, equilibrium, collision).");
  params.addParam<std::vector<TensorOutputBufferName>>(
      "buffer", {}, "Distribution buffers streamed into, one per f_old entry");

  params.addParam<std::vector<TensorInputBufferName>>(
      "f_old", {}, "Post-collision distributions streamed from (their previous substep's state)");
  return params;
}

LBMSolver::LBMSolver(const InputParameters & parameters)
  : TensorSolver(parameters),
    _lattice(_tensor_problem.getLattice()),
    _radius(_tensor_problem.getLatticeGhostRadius())
{
  std::vector<TensorOutputBufferName> output_buffer_names =
      getParam<std::vector<TensorOutputBufferName>>("buffer");

  std::vector<TensorInputBufferName> input_buffer_names =
      getParam<std::vector<TensorInputBufferName>>("f_old");

  const auto n = output_buffer_names.size();

  if (input_buffer_names.size() != n || output_buffer_names.size() != n)
    paramError("buffer", "Must have the same number of entries as 'f_old'");

  // ensure input and output buffers are distinct
  for (const auto i : make_range(n))
  {
    if (input_buffer_names[i] == output_buffer_names[i])
      paramError("f_old",
                 "Input buffer and output buffer must be distinct; buffer '",
                 input_buffer_names[i],
                 "' was provided for both.");
    _variables.push_back(Variable{getOutputBufferByName(output_buffer_names[i]),
                                  getBufferOldByName(input_buffer_names[i], 1, _radius)});
  }
}

void
LBMSolver::addOwnedBuffers(std::set<std::string> & owned) const
{
  // what they write, and the history they read
  for (const auto & bc : _tensor_problem.populationBCs())
  {
    bc->writtenBuffers(owned);
    if (bc->isParamValid("f_old"))
      owned.insert(bc->getParam<TensorInputBufferName>("f_old"));
  }
}

void
LBMSolver::substep()
{
  // streaming reads the neighbors' old distributions; the boundary conditions then rewrite the
  // populations streamed in from outside the domain, and the root compute (collision, moments)
  // reads the result
  stream();
  _tensor_problem.applyPopulationBCs();
  _tensor_problem.runCompute(*_compute);
}

void
LBMSolver::stream()
{
  // Ensure all input buffers have the same ghost layers
  for (const auto & [name, ghost] : _input_buffer_ghost_layers)
    if (ghost != _radius)
      mooseError(
          "Ghost layer mismatch! Expected all input buffers to have the same ghost layer size'",
          _radius,
          "' but buffer '",
          name,
          "' has ghost layer size '",
          ghost,
          "'.");

  // the lattice shifts once, from the host tables (no device sync)
  if (_shifts.empty())
  {
    const auto & h = _lattice.host();
    for (int i = 0; i < _lattice._q; i++)
      _shifts.push_back({h.ex[i], h.ey[i], h.ez[i]});
  }

  if (_variables[0]._f_old.empty())
    return;

  // stream from the halo: the exchange wrapped it on the periodic axes; on the other faces the
  // populations streamed in from the halo are rewritten by the population boundary conditions
  const auto & owned = _tensor_problem.getOwnedShape();
  const int64_t halo = _radius;
  for (const auto v : index_range(_variables))
  {
    auto & [u, f_old] = _variables[v];
    // detach from old state (advanceState does a shallow copy, so u and
    // u_old share storage; copying into separate storage prevents in-place streaming from
    // corrupting the old state that boundary conditions may still need)
    u = nextBuffer(v, u).copy_(u);

    // define the owned region of u
    auto u_owned = u;
    for (unsigned int d = 0; d < _dim; d++)
      u_owned = u_owned.narrow(d, halo, owned[d]);

    for (int i = 0; i < _lattice._q; i++)
    {
      // stream via slicing with pre-extracted shifts
      auto f_shifted = f_old[0];
      for (unsigned int d = 0; d < _dim; d++)
        f_shifted = f_shifted.narrow(d, halo - _shifts[i][d], owned[d]);

      u_owned.select(-1, i).copy_(f_shifted.select(-1, i));
    }

    _tensor_problem.solidMask().fill(u_owned, 0);
  }
}

torch::Tensor
LBMSolver::nextBuffer(std::size_t v, const torch::Tensor & u)
{
  // Reuse the tensor this variable held two substeps ago when nothing else references its
  // storage anymore, instead of allocating (and page-faulting) a new lattice every substep.
  if (_spare.size() < _variables.size())
    _spare.resize(_variables.size());

  auto & spare = _spare[v];
  const bool reusable = spare.defined() && spare.use_count() == 1 &&
                        spare.storage().use_count() == 1 && spare.sizes() == u.sizes() &&
                        spare.strides() == u.strides() && spare.dtype() == u.dtype() &&
                        spare.device() == u.device();
  auto next = reusable ? spare : torch::empty_like(u);
  spare = u;
  return next;
}
