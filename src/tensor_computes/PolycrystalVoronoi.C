/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "PolycrystalVoronoi.h"

#include "DomainAction.h"
#include "GrainRemap.h"
#include "HaloCommunication.h"
#include "MarlinUtils.h"
#include "TensorProblem.h"
#include "VoronoiTessellation.h"

#include <mpi.h>

registerMooseObject("MarlinApp", PolycrystalVoronoi);

InputParameters
PolycrystalVoronoi::validParams()
{
  InputParameters params = TensorOperatorBase::validParams();
  params.addClassDescription(
      "Polycrystal initial condition: diffuse Voronoi tessellation of random seed points on a "
      "limited number of order parameters, with an optional grain id field.");
  params.addRequiredParam<std::vector<TensorOutputBufferName>>(
      "op_buffers", "Order parameter buffers to initialize (one per order parameter).");
  params.addRequiredRangeCheckedParam<unsigned int>(
      "num_grains", "num_grains > 1", "Number of grains (seed points).");
  params.addParam<unsigned int>("seed", 0, "Seed of the random grain positions.");
  params.addRangeCheckedParam<Real>(
      "min_seed_distance",
      0.0,
      "min_seed_distance >= 0",
      "Minimum distance between seed points (avoids very small grains).");
  params.addRequiredRangeCheckedParam<Real>(
      "interface_width",
      "interface_width > 0",
      "Width of the diffuse interfaces: the order parameter of a grain is "
      "0.5*(1+tanh(2*d/interface_width)) at the distance d inside the grain boundary.");
  params.addParam<TensorOutputBufferName>(
      "grain_id_buffer",
      "Output buffer holding the grain id (seed index) of every cell, e.g. for the "
      "initial_grain_id_buffer of a GrainTracker.");
  return params;
}

PolycrystalVoronoi::PolycrystalVoronoi(const InputParameters & parameters)
  : TensorOperatorBase(parameters),
    _n_grains(getParam<unsigned int>("num_grains")),
    _seed(getParam<unsigned int>("seed")),
    _min_seed_distance(getParam<Real>("min_seed_distance")),
    _interface_width(getParam<Real>("interface_width")),
    _grain_id_output(nullptr)
{
  const auto & names = getParam<std::vector<TensorOutputBufferName>>("op_buffers");
  if (names.empty())
    paramError("op_buffers", "At least one order parameter buffer is required.");
  for (const auto & name : names)
    _op_outputs.push_back(&getOutputBufferByName<torch::Tensor>(name));
  if (isParamValid("grain_id_buffer"))
    _grain_id_output =
        &getOutputBufferByName<torch::Tensor>(getParam<TensorOutputBufferName>("grain_id_buffer"));
}

torch::Tensor
PolycrystalVoronoi::toBufferLayout(const torch::Tensor & owned_values) const
{
  const int64_t pad = _domain.isRealSpaceMode() ? _tensor_problem.getMaxGhostLayer() : 0;
  if (pad == 0)
    return owned_values;
  auto shape = owned_values.sizes().vec();
  for (unsigned int d = 0; d < _dim; ++d)
    shape[d] += 2 * pad;
  auto out = torch::zeros(shape, owned_values.options());
  auto inner = out;
  for (unsigned int d = 0; d < _dim; ++d)
    inner = inner.narrow(d, pad, owned_values.size(d));
  inner.copy_(owned_values);
  return out;
}

void
PolycrystalVoronoi::computeBuffer()
{
  using namespace VoronoiTessellation;

  const auto comm = _domain.getMPIComm();
  int n_ranks = 1, rank = 0;
  MPI_Comm_size(comm, &n_ranks);
  MPI_Comm_rank(comm, &rank);

  const int dim = static_cast<int>(_dim);
  const auto owned = _domain.getLocalGridSize();
  const auto global = _domain.getGridSize();
  std::array<int64_t, 3> begin, end;
  _domain.getLocalBounds(rank, begin, end);
  const auto periodic = _domain.getPeriodicDirections();

  bool partitioned = false;
  for (int d = 0; d < dim; ++d)
    if (owned[d] != global[d])
      partitioned = true;
  // on replicated layouts every rank computes the identical full field
  const int comm_ranks = (_domain.isRealSpaceMode() || partitioned) ? n_ranks : 1;

  // the owned block plus one layer of cells: the tessellation is a function of
  // the position only, so the neighbors' cells are evaluated, not exchanged
  Grid grid;
  grid.dim = dim;
  for (int d = 0; d < dim; ++d)
  {
    grid.n[d] = owned[d] + 2;
    grid.begin[d] = begin[d] - 1;
    grid.min[d] = _domain.getDomainMin()(d);
    grid.spacing[d] = _domain.getGridSpacing()(d);
    grid.length[d] = _domain.getDomainMax()(d) - _domain.getDomainMin()(d);
    grid.periodic[d] = periodic[d];
  }

  const auto seeds = generateSeeds(_n_grains, grid, _seed, _min_seed_distance);
  const auto tessellation = nearestTwoSeeds(seeds, grid, MooseTensor::floatTensorOptions());

  // order parameter of the nearest grain; beyond the cutoff the second grain is absent
  const Real cutoff = 3.0 * _interface_width;
  const auto second_present = tessellation.distance < cutoff;
  const auto profile = torch::where(second_present,
                                    0.5 * (1.0 + torch::tanh(2.0 * tessellation.distance /
                                                             _interface_width)),
                                    torch::ones_like(tessellation.distance));

  // grains that may not share an order parameter: grains with overlapping
  // fields and grains owning neighboring cells
  auto pairs = GrainRemap::extractProximityPairs(
      torch::where(second_present, tessellation.nearest, torch::full_like(tessellation.nearest, -1)),
      tessellation.second.unsqueeze(-1));
  const auto touching =
      GrainRemap::extractStackAdjacencyPairs(tessellation.nearest.unsqueeze(-1), dim);
  pairs.insert(pairs.end(), touching.begin(), touching.end());
  pairs = HaloCommunication::allgatherPairs(pairs, comm, comm_ranks);
  if (comm_ranks == 1)
  {
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  }

  const int n_colors = static_cast<int>(_op_outputs.size());
  int colors_needed = 0;
  const auto colors = balancedColoring(_n_grains, pairs, n_colors, colors_needed);
  if (colors_needed > n_colors)
    paramError("op_buffers",
               "The ",
               _n_grains,
               " grains need at least ",
               colors_needed,
               " order parameters (",
               n_colors,
               " given).");

  // owned region
  const auto crop = [&](const torch::Tensor & t)
  {
    auto view = t;
    for (int d = 0; d < dim; ++d)
      view = view.narrow(d, 1, owned[d]);
    return view;
  };
  const auto nearest = crop(tessellation.nearest);
  const auto second = crop(tessellation.second);
  const auto value = crop(profile);

  std::vector<int64_t> color_map(colors.begin(), colors.end());
  const auto nearest_color = GrainRemap::applyLabelMap(nearest, color_map);
  const auto second_color = GrainRemap::applyLabelMap(second, color_map);
  const auto zero = torch::zeros_like(value);
  for (int c = 0; c < n_colors; ++c)
    *_op_outputs[c] = toBufferLayout(torch::where(nearest_color == c, value, zero) +
                                     torch::where(second_color == c, 1.0 - value, zero));

  if (_grain_id_output)
    *_grain_id_output = toBufferLayout(nearest.to(MooseTensor::floatTensorOptions()));

  _console << "PolycrystalVoronoi '" << name() << "': " << _n_grains << " grains on "
           << colors_needed << " of " << n_colors << " order parameters" << std::endl;
}
