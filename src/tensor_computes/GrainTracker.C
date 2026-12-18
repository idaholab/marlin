/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GrainTracker.h"

#include "DomainAction.h"
#include "HaloCommunication.h"
#include "MarlinUtils.h"
#include "TensorBuffer.h"
#include "TensorProblem.h"

#include <mpi.h>

#include <algorithm>
#include <limits>
#include <numeric>

registerMooseObject("MarlinApp", GrainTracker);

namespace
{

/// Allgather a variable-length int64 vector from all ranks (identity for one rank).
std::vector<int64_t>
allgatherInt64(const std::vector<int64_t> & local, MPI_Comm comm, int n_ranks)
{
  if (n_ranks == 1)
    return local;

  const int n_local = static_cast<int>(local.size());
  std::vector<int> counts(n_ranks);
  MPI_Allgather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);

  std::vector<int> displs(n_ranks, 0);
  for (int r = 1; r < n_ranks; ++r)
    displs[r] = displs[r - 1] + counts[r - 1];
  const int total = displs[n_ranks - 1] + counts[n_ranks - 1];

  std::vector<int64_t> result(total);
  MPI_Allgatherv(local.data(),
                 n_local,
                 MPI_INT64_T,
                 result.data(),
                 counts.data(),
                 displs.data(),
                 MPI_INT64_T,
                 comm);
  return result;
}

std::vector<std::pair<int64_t, int64_t>>
allgatherPairs(const std::vector<std::pair<int64_t, int64_t>> & local, MPI_Comm comm, int n_ranks)
{
  std::vector<int64_t> flat;
  flat.reserve(local.size() * 2);
  for (const auto & [a, b] : local)
  {
    flat.push_back(a);
    flat.push_back(b);
  }
  const auto all = allgatherInt64(flat, comm, n_ranks);

  std::vector<std::pair<int64_t, int64_t>> pairs;
  pairs.reserve(all.size() / 2);
  for (std::size_t i = 0; i + 1 < all.size(); i += 2)
    pairs.emplace_back(all[i], all[i + 1]);
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  return pairs;
}

} // namespace

InputParameters
GrainTracker::validParams()
{
  InputParameters params = TensorOperatorBase::validParams();
  params.addClassDescription(
      "Tracks grains in a multi-order-parameter phase field model, maintains persistent grain "
      "identities, and remaps grains to different order parameters when grains sharing an order "
      "parameter approach each other closer than the exclusion distance.");
  params.addRequiredParam<std::vector<TensorInputBufferName>>(
      "op_buffers", "Order parameter buffers (one per order parameter, remapped in place).");
  params.addRangeCheckedParam<Real>(
      "threshold", 0.1, "threshold > 0", "Phase field threshold for grain detection.");
  params.addRangeCheckedParam<unsigned int>(
      "halo_width",
      2,
      "halo_width >= 1",
      "Exclusion distance in cells. Grains sharing an order parameter are remapped when their "
      "footprints dilated by this distance touch; remapping moves the field within the same "
      "dilated footprint, so choose a few interface widths.");
  MooseEnum connectivity("minimal full", "minimal");
  params.addParam<MooseEnum>(
      "connectivity",
      connectivity,
      "Neighbor connectivity for grain detection: minimal (face neighbors, 4/6) or full "
      "(including corners, 8/26).");
  params.addParam<Real>("tracking_tolerance",
                        3.0,
                        "Grains are tracked by overlap with their previous footprint. A grain "
                        "that overlaps nothing is matched to a grain that vanished without "
                        "overlap if their centroids are within this distance (in cells).");
  params.addParam<Real>("tracking_volume_ratio",
                        4.0,
                        "Maximum relative volume change for the centroid based matching of "
                        "non-overlapping grains (0 disables the check).");
  params.addParam<TensorInputBufferName>(
      "initial_grain_id_buffer",
      "Buffer holding a grain id per cell (non-negative integers, negative for no grain), "
      "e.g. from the initial condition. Grains detected in the first tracking step take "
      "their persistent id from this map.");
  params.addRangeCheckedParam<unsigned int>(
      "interval", 1, "interval > 0", "Run the tracker every `interval` executions.");
  params.addParam<TensorOutputBufferName>(
      "grain_id_buffer", "Optional output buffer holding the persistent grain id per cell.");
  params.addParam<bool>(
      "remap_old_states", true, "Also remap old states (time integrator history).");
  MooseEnum id_stack_type("int64 int32", "int64");
  params.addParam<MooseEnum>(
      "id_stack_type",
      id_stack_type,
      "Integer type of the per order parameter grain id stacks. They hold one id per order "
      "parameter and cell and dominate the memory of a tracking step; int32 halves them and "
      "is sufficient as long as all grain ids are below 2^31.");
  MooseEnum on_conflict("error warn", "error");
  params.addParam<MooseEnum>("on_conflict",
                             on_conflict,
                             "Behavior when grains cannot be assigned conflict-free order "
                             "parameters (more mutually close grains than order parameters).");
  return params;
}

GrainTracker::GrainTracker(const InputParameters & parameters)
  : TensorOperatorBase(parameters),
    _op_names(getParam<std::vector<TensorInputBufferName>>("op_buffers")),
    _threshold(getParam<Real>("threshold")),
    _halo_width(getParam<unsigned int>("halo_width")),
    _connectivity(getParam<MooseEnum>("connectivity")),
    _tracking_tolerance(getParam<Real>("tracking_tolerance")),
    _tracking_volume_ratio(getParam<Real>("tracking_volume_ratio")),
    _interval(getParam<unsigned int>("interval")),
    _remap_old_states(getParam<bool>("remap_old_states")),
    _on_conflict(getParam<MooseEnum>("on_conflict")),
    _stack_dtype(getParam<MooseEnum>("id_stack_type") == "int32" ? torch::kInt32 : torch::kInt64),
    _grain_id_buffer(nullptr),
    _initial_grain_ids(isParamValid("initial_grain_id_buffer")
                           ? &getInputBufferByName(
                                 getParam<TensorInputBufferName>("initial_grain_id_buffer"))
                           : nullptr),
    _next_persistent_id(0),
    _event_counts{},
    _tracking_step(0),
    _execution_count(0),
    _total_remaps(0),
    _last_conflicts(0)
{
  if (_op_names.empty())
    paramError("op_buffers", "At least one order parameter buffer is required.");

  // no ghost layers are requested: the tracker fills the halo ring of its own work tensor, so the
  // buffers need neither a halo_width deep padding nor boundary conditions on non-periodic faces
  for (const auto & name : _op_names)
  {
    getInputBufferByName(name);
    _op_tensors.push_back(&_tensor_problem.getBuffer<torch::Tensor>(name));
    _op_buffers.push_back(dynamic_cast<TensorBuffer<torch::Tensor> *>(&getBufferBase(name)));
  }

  // lets other computes of the group order themselves after the tracker
  _supplied_buffers.insert(dependencyItem(name()));

  if (isParamValid("grain_id_buffer"))
    _grain_id_buffer =
        &getOutputBufferByName<torch::Tensor>(getParam<TensorOutputBufferName>("grain_id_buffer"));
}

void
GrainTracker::check()
{
  const auto owned = _domain.getLocalGridSize();
  const auto global = _domain.getGridSize();

  bool partitioned = false;
  for (unsigned int d = 0; d < _dim; ++d)
    if (owned[d] != global[d])
      partitioned = true;

  if (_domain.isRealSpaceMode() || partitioned)
    for (unsigned int d = 0; d < _dim; ++d)
      if (static_cast<int64_t>(2 * _halo_width + 1) > owned[d])
        mooseError("The tracking ghost ring (2*halo_width+1 = ",
                   2 * _halo_width + 1,
                   " cells) exceeds the owned local extent (",
                   owned[d],
                   ") in direction ",
                   d,
                   ". Reduce halo_width or use fewer ranks.");
}

void
GrainTracker::recordEvents(std::vector<GrainRemap::GrainEvent> events)
{
  _events = std::move(events);
  for (const auto & e : _events)
    _event_counts[e.type]++;
}

void
GrainTracker::computeBuffer()
{
  if (_execution_count++ % _interval != 0)
    return;
  trackAndRemap();
}

torch::Tensor
GrainTracker::ownedRegion(const torch::Tensor & t, int64_t pad) const
{
  const auto owned = _domain.getLocalGridSize();
  auto view = t;
  for (unsigned int d = 0; d < _dim; ++d)
    view = view.narrow(d, pad, owned[d]);
  return view;
}

torch::Tensor
GrainTracker::toBufferLayout(const torch::Tensor & owned_values,
                             const std::vector<Real> & fill) const
{
  const int64_t buffer_pad = _domain.isRealSpaceMode() ? _tensor_problem.getMaxGhostLayer() : 0;
  const auto values = owned_values.to(MooseTensor::floatTensorOptions());
  if (buffer_pad == 0)
    return values;

  auto shape = values.sizes().vec();
  for (unsigned int d = 0; d < _dim; ++d)
    shape[d] += 2 * buffer_pad;
  torch::Tensor out;
  if (fill.size() == 1)
    out = torch::full(shape, fill[0], values.options());
  else
    out = torch::tensor(fill, values.options()).expand(shape).clone();
  ownedRegion(out, buffer_pad).copy_(values);
  return out;
}

std::vector<torch::Tensor>
GrainTracker::cropOpBuffers(int64_t buffer_pad)
{
  const auto owned = _domain.getLocalGridSize();
  std::vector<torch::Tensor> crops;
  crops.reserve(_op_tensors.size());
  for (std::size_t c = 0; c < _op_tensors.size(); ++c)
  {
    auto & buf = *_op_tensors[c];
    if (!buf.defined())
      mooseError("Order parameter buffer '", _op_names[c], "' is not initialized.");
    // materialize lazy views (e.g. zero-stride expanded constants) so the remap
    // can write back into the buffer
    if (!buf.is_contiguous())
      buf = buf.contiguous();
    if (buf.dim() < static_cast<int64_t>(_dim))
      mooseError("Order parameter buffer '",
                 _op_names[c],
                 "' has fewer dimensions (",
                 buf.dim(),
                 ") than the domain (",
                 _dim,
                 "). Make sure its initial condition produces a full field.");
    for (unsigned int d = 0; d < _dim; ++d)
      if (buf.size(d) != owned[d] + 2 * buffer_pad)
        mooseError("Order parameter buffer '",
                   _op_names[c],
                   "' has unexpected extent ",
                   buf.size(d),
                   " in direction ",
                   d,
                   " (expected ",
                   owned[d] + 2 * buffer_pad,
                   ").");

    crops.push_back(ownedRegion(buf, buffer_pad));
  }
  return crops;
}

void
GrainTracker::trackAndRemap()
{
  using namespace GrainRemap;

  // check() is only invoked for computes of the Solve group
  if (_tracking_step == 0)
    check();

  const bool realspace = _domain.isRealSpaceMode();
  const auto comm = _domain.getMPIComm();
  int n_ranks = 1, rank = 0;
  MPI_Comm_size(comm, &n_ranks);
  MPI_Comm_rank(comm, &rank);

  const int spatial_dim = static_cast<int>(_dim);
  const int n_colors = static_cast<int>(_op_names.size());
  const auto owned = _domain.getLocalGridSize();
  const auto global = _domain.getGridSize();
  std::array<int64_t, 3> begin, end;
  _domain.getLocalBounds(rank, begin, end);
  const auto periodic = _domain.getPeriodicDirections();

  // spectral solves are periodic, but the tracker only wraps the declared directions
  if (_tracking_step == 0 && !realspace)
    for (int d = 0; d < spatial_dim; ++d)
      if (!periodic[d])
      {
        _console << COLOR_YELLOW << "GrainTracker '" << name()
                 << "': not all directions are listed in Domain/periodic_directions. Grains "
                    "crossing a boundary that is not listed are tracked as separate grains and "
                    "are not kept apart across it. List the periodic directions if the fields "
                    "wrap around.\n"
                 << COLOR_DEFAULT << std::flush;
        break;
      }

  // Layouts:
  // - distributed (REAL_SPACE, FFT_SLAB, FFT_PENCIL): the tracker assembles a
  //   work tensor of the owned region plus a 2*halo_width+1 ring and fills the ring
  //   by ghost exchange (neighbouring ranks and periodic images). The ring on a
  //   non-periodic physical face stays empty (zero), so no grain extends there.
  //   REAL_SPACE buffers carry the problem's padding, which is cropped away.
  // - serial or replicated: full domain on every rank; periodicity is handled
  //   by in-tensor wrap, no ring is needed.
  bool partitioned = false;
  for (int d = 0; d < spatial_dim; ++d)
    if (owned[d] != global[d])
      partitioned = true;

  const int64_t buffer_pad = realspace ? _tensor_problem.getMaxGhostLayer() : 0;

  // ranks participating in tracking collectives; on replicated layouts every
  // rank sees the full domain and computes the identical result locally
  const bool distributed = realspace || partitioned;
  const int comm_ranks = distributed ? n_ranks : 1;
  const int my_part = distributed ? rank : 0;
  // ghost ring: proximity detection looks 2*halo_width+1 cells beyond the owned region
  const int64_t hw = distributed ? 2 * _halo_width + 1 : 0;
  const bool ghosted = hw > 0;

  Geometry geom;
  geom.spatial_dim = spatial_dim;
  geom.pad = hw;
  for (int d = 0; d < spatial_dim; ++d)
  {
    geom.owned[d] = owned[d];
    geom.global[d] = global[d];
    geom.global_begin[d] = begin[d];
    geom.periodic[d] = periodic[d];
  }

  // without a ghost ring periodicity is handled by in-tensor wrap; with one it
  // is handled through the (wrap-copied or exchanged) halo ring
  std::array<bool, 3> wrap{{false, false, false}};
  if (!ghosted)
    for (int d = 0; d < spatial_dim; ++d)
      wrap[d] = periodic[d];

  GrainRemapOptions options;
  options.threshold = _threshold;
  options.connectivity =
      _connectivity == "full" ? (spatial_dim == 2 ? 8 : 26) : (spatial_dim == 2 ? 4 : 6);
  options.halo_width = static_cast<int>(_halo_width);
  options.tracking_tolerance = _tracking_tolerance;
  options.tracking_volume_ratio = _tracking_volume_ratio;
  options.wrap = wrap;
  options.stack_dtype = _stack_dtype;

  // assemble the stacked working field (owned region + active halo ring)
  // owned views of the buffers (written back after remapping)
  const auto crops = cropOpBuffers(buffer_pad);
  torch::Tensor eta;
  if (ghosted)
  {
    std::vector<int64_t> padded_shape;
    for (int d = 0; d < spatial_dim; ++d)
      padded_shape.push_back(owned[d] + 2 * hw);
    padded_shape.push_back(n_colors);
    eta = torch::zeros(padded_shape, crops[0].options());
    auto inner = eta;
    for (int d = 0; d < spatial_dim; ++d)
      inner = inner.narrow(d, hw, owned[d]);
    inner.copy_(torch::stack(crops, -1));
    HaloCommunication::exchangeGhostTensor(eta, hw, _domain);
  }
  else
    eta = torch::stack(crops, -1);

  // detection (the ring on non-periodic faces is zero, below any threshold > 0)
  // and connected component labeling of all colors in one pass, rank-local numbering
  std::vector<int64_t> color_offsets, color_counts;
  auto labels = labelColoredComponents(computeCellColors(eta, _threshold),
                                       n_colors,
                                       options.connectivity,
                                       wrap,
                                       color_offsets,
                                       color_counts);

  // globally unique label numbering across ranks
  std::vector<int64_t> all_counts(static_cast<std::size_t>(n_colors) * comm_ranks);
  if (comm_ranks == 1)
    all_counts = color_counts;
  else
    MPI_Allgather(
        color_counts.data(), n_colors, MPI_INT64_T, all_counts.data(), n_colors, MPI_INT64_T, comm);

  std::vector<int64_t> rank_base(comm_ranks, 0);
  int64_t n_labels = 0;
  std::vector<int> label_color;
  for (int r = 0; r < comm_ranks; ++r)
  {
    rank_base[r] = n_labels;
    for (int c = 0; c < n_colors; ++c)
    {
      const auto count = all_counts[static_cast<std::size_t>(r) * n_colors + c];
      label_color.insert(label_color.end(), count, c);
      n_labels += count;
    }
  }

  if (n_labels == 0)
  {
    // no grains anywhere; reset state (all ranks reach this together)
    std::vector<GrainEvent> events;
    for (const auto & g : _grains)
      events.push_back({GrainEvent::VANISHED, g.persistent_id, -1});
    recordEvents(std::move(events));
    _grains.clear();
    _last_conflicts = 0;
    _tracking_step++;
    _persistent_ids =
        torch::full(std::vector<int64_t>(owned.begin(), owned.begin() + spatial_dim),
                    -1,
                    torch::TensorOptions().dtype(torch::kInt64).device(eta.device()));
    std::vector<int64_t> stack_shape(owned.begin(), owned.begin() + spatial_dim);
    stack_shape.push_back(n_colors);
    _op_persistent_ids = torch::full(stack_shape, -1, _persistent_ids.options().dtype(_stack_dtype));
    if (_grain_id_buffer)
      *_grain_id_buffer =
          torch::full(_op_tensors[0]->sizes(), -1.0, MooseTensor::floatTensorOptions());
    return;
  }

  if (rank_base[my_part] != 0)
    labels = torch::where(labels >= 0, labels + rank_base[my_part], labels);

  // additive moments for all global labels (other ranks' entries stay zero)
  auto moments = computeComponentMoments(labels, n_labels, geom);
  if (comm_ranks > 1)
  {
    std::vector<double> packed(static_cast<std::size_t>(n_labels) * ComponentMoments::packed_size);
    for (int64_t l = 0; l < n_labels; ++l)
      moments[l].pack(packed.data() + l * ComponentMoments::packed_size);
    MPI_Allreduce(
        MPI_IN_PLACE, packed.data(), static_cast<int>(packed.size()), MPI_DOUBLE, MPI_SUM, comm);
    for (int64_t l = 0; l < n_labels; ++l)
      moments[l].unpack(packed.data() + l * ComponentMoments::packed_size);
  }

  // stitch labels across rank seams and periodic boundaries via ghost exchange
  std::vector<std::pair<int64_t, int64_t>> equivalences;
  if (ghosted)
  {
    auto pre = labels.clone();
    HaloCommunication::exchangeGhostTensor(labels, hw, _domain);
    equivalences = detectSeamEquivalences(pre, labels, geom);
  }
  if (comm_ranks > 1)
    equivalences = allgatherPairs(equivalences, comm, comm_ranks);

  int64_t n_grains = 0;
  auto label_to_grain = mergeLabels(n_labels, equivalences, n_grains);

  // number the grains by their smallest global cell index, so that everything
  // downstream (tie breaking, id issuance) is independent of the decomposition
  auto label_min_index = computeComponentMinIndex(labels, n_labels, geom);
  if (comm_ranks > 1)
    MPI_Allreduce(MPI_IN_PLACE,
                  label_min_index.data(),
                  static_cast<int>(label_min_index.size()),
                  MPI_INT64_T,
                  MPI_MIN,
                  comm);
  const auto grain_min_index = sortGrainsByMinIndex(label_to_grain, label_min_index, n_grains);
  auto grains = finalizeGrains(moments, label_to_grain, label_color, n_grains, geom);
  for (int64_t g = 0; g < n_grains; ++g)
    grains[g].min_index = grain_min_index[g];

  auto grain_ids = applyLabelMap(labels, label_to_grain);

  // persistent grain identities: overlap of the owned cells with the persistent
  // id grid of the previous tracking step (or the user supplied grain id map)
  torch::Tensor previous_ids = _persistent_ids;
  if (_tracking_step == 0 && _initial_grain_ids)
  {
    if (!_initial_grain_ids->defined())
      paramError("initial_grain_id_buffer", "The initial grain id buffer is not initialized.");
    auto initial = *_initial_grain_ids;
    for (unsigned int d = 0; d < _dim; ++d)
      if (initial.dim() <= static_cast<int64_t>(d) || initial.size(d) != owned[d] + 2 * buffer_pad)
        paramError("initial_grain_id_buffer",
                   "The initial grain id buffer must be a scalar field on the full grid.");
    previous_ids = ownedRegion(initial, buffer_pad).round().to(torch::kInt64).clamp_min(-1);

    // ids issued by the tracker start above the largest id of the map
    int64_t max_id = previous_ids.numel() ? previous_ids.max().item<int64_t>() : -1;
    if (comm_ranks > 1)
      MPI_Allreduce(MPI_IN_PLACE, &max_id, 1, MPI_INT64_T, MPI_MAX, comm);
    _next_persistent_id = std::max(_next_persistent_id, max_id + 1);
  }

  auto overlaps = computeOverlaps(ownedRegion(grain_ids, hw), previous_ids);
  if (comm_ranks > 1)
  {
    std::vector<int64_t> flat;
    flat.reserve(overlaps.size() * Overlap::packed_size);
    for (const auto & o : overlaps)
      flat.insert(flat.end(), {o.current, o.previous, o.count});
    const auto all = allgatherInt64(flat, comm, comm_ranks);
    overlaps.clear();
    for (std::size_t i = 0; i + 2 < all.size(); i += Overlap::packed_size)
      overlaps.push_back({all[i], all[i + 1], all[i + 2]});
  }
  overlaps = mergeOverlaps(std::move(overlaps));

  std::vector<GrainEvent> events;
  matchByOverlap(_grains, grains, overlaps, options, geom, _next_persistent_id, events);
  recordEvents(std::move(events));

  // proximity graph: grains separated by a gap of at most 2*halo_width cells.
  // The per-color id stack dilates every grain through the grains of other colors.
  std::vector<int> grain_colors(grains.size());
  for (std::size_t i = 0; i < grains.size(); ++i)
    grain_colors[i] = grains[i].color;
  auto id_stack = expandLabels(stackColorLabels(grain_ids, grain_colors, n_colors, _stack_dtype),
                               static_cast<int>(_halo_width),
                               wrap,
                               spatial_dim);

  auto adjacency_pairs = proximityPairs(
      grain_ids, id_stack, static_cast<int>(_halo_width), spatial_dim, wrap, hw);
  if (comm_ranks > 1)
    adjacency_pairs = allgatherPairs(adjacency_pairs, comm, comm_ranks);
  const auto adjacency = buildAdjacencyLists(n_grains, adjacency_pairs);

  // recolor, processing large grains first (deterministic across ranks)
  std::vector<int> initial_colors(grains.size());
  for (std::size_t i = 0; i < grains.size(); ++i)
    initial_colors[i] = grains[i].color;
  std::vector<int64_t> order(grains.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(),
            order.end(),
            [&grains](int64_t a, int64_t b)
            {
              if (grains[a].volume != grains[b].volume)
                return grains[a].volume > grains[b].volume;
              return a < b;
            });

  std::vector<int64_t> conflicts;
  const auto new_colors = greedyRecolor(adjacency, initial_colors, n_colors, order, conflicts);
  _last_conflicts = conflicts.size();
  if (!conflicts.empty())
  {
    std::string ids;
    for (const auto gid : conflicts)
      ids += " " + std::to_string(grains[gid].persistent_id);
    const auto message = "GrainTracker could not assign conflict-free order parameters to " +
                         std::to_string(conflicts.size()) + " grain(s) (persistent ids:" + ids +
                         "). Increase the number of order parameters or reduce halo_width.";
    if (_on_conflict == "error")
      mooseError(message);
    else
      mooseWarning(message);
  }

  std::vector<int64_t> remapped;
  for (std::size_t i = 0; i < grains.size(); ++i)
  {
    grains[i].new_color = new_colors[i];
    if (new_colors[i] != grains[i].color)
      remapped.push_back(static_cast<int64_t>(i));
  }

  // move recolored grains to their new order parameters (expanded footprint only)
  if (!remapped.empty())
  {
    remapOrderParameterStack(eta, id_stack, new_colors);

    // write back the owned region of the work tensor (stale buffer ghosts are refreshed by the
    // problem's exchange before the next ghosted read)
    const auto inner = ownedRegion(eta, hw);
    for (int c = 0; c < n_colors; ++c)
      crops[c].copy_(inner.select(-1, c));

    // remap the time integrator history consistently. Stored states have the
    // buffer layout (padded in REAL_SPACE mode); only their owned region is remapped.
    if (_remap_old_states)
    {
      const auto owned_stack = ownedRegion(id_stack, hw);

      std::size_t n_states = std::numeric_limits<std::size_t>::max();
      for (auto * buf : _op_buffers)
        n_states = std::min(n_states, buf ? buf->getOldTensorRef().size() : std::size_t(0));
      if (n_states == std::numeric_limits<std::size_t>::max())
        n_states = 0;

      for (std::size_t s = 0; s < n_states; ++s)
      {
        std::vector<torch::Tensor> old_crops;
        bool usable = true;
        for (std::size_t c = 0; c < _op_buffers.size(); ++c)
        {
          auto & state = _op_buffers[c]->getOldTensorRef()[s];
          if (!state.defined() || !state.sizes().equals(_op_tensors[c]->sizes()))
          {
            usable = false;
            break;
          }
          old_crops.push_back(ownedRegion(state, buffer_pad));
        }
        if (!usable)
          continue;

        auto old_eta = torch::stack(old_crops, -1);
        remapOrderParameterStack(old_eta, owned_stack, new_colors);
        for (int c = 0; c < n_colors; ++c)
          old_crops[c].copy_(old_eta.select(-1, c));
      }
    }

    id_stack = remapIdStack(id_stack, new_colors);
    _total_remaps += remapped.size();
  }

  // persistent ids per cell (dominant grain) and per order parameter (after the remap)
  std::vector<int64_t> persistent_map(grains.size());
  for (std::size_t i = 0; i < grains.size(); ++i)
    persistent_map[i] = grains[i].persistent_id;
  _persistent_ids = ownedRegion(applyLabelMap(grain_ids, persistent_map), hw).contiguous();
  _op_persistent_ids = applyLabelMapStack(ownedRegion(id_stack, hw), persistent_map);
  _tracking_step++;

  // optional persistent grain id output for visualization/postprocessing
  if (_grain_id_buffer)
    *_grain_id_buffer = toBufferLayout(_persistent_ids, {-1.0});

  _console << "GrainTracker '" << name() << "': " << grains.size() << " grain(s)";
  if (!remapped.empty())
    _console << ", remapped " << remapped.size() << " grain(s)";
  if (_tracking_step > 1)
  {
    static const std::array<const char *, GrainEvent::n_types> event_names{
        {"nucleated", "split", "absorbed", "vanished"}};
    std::array<std::size_t, GrainEvent::n_types> counts{};
    for (const auto & e : _events)
      counts[e.type]++;
    for (int t = 0; t < GrainEvent::n_types; ++t)
      if (counts[t])
        _console << ", " << counts[t] << " " << event_names[t];
  }
  _console << std::endl;

  _grains = std::move(grains);
}
