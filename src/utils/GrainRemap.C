/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GrainRemap.h"

#include "MooseError.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <map>
#include <tuple>
#include <set>

namespace GrainRemap
{
namespace
{

constexpr double pi = 3.14159265358979323846;

std::vector<std::array<int, 3>>
neighborOffsets(int spatial_dim, int connectivity)
{
  std::vector<std::array<int, 3>> offsets;
  if (spatial_dim == 2)
  {
    if (connectivity != 4 && connectivity != 8)
      mooseError("2D connectivity must be 4 or 8.");
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx)
      {
        if (dx == 0 && dy == 0)
          continue;
        if (connectivity == 4 && std::abs(dx) + std::abs(dy) != 1)
          continue;
        offsets.push_back({dy, dx, 0});
      }
    return offsets;
  }

  if (spatial_dim != 3)
    mooseError("Spatial dimension must be 2 or 3.");

  if (connectivity != 6 && connectivity != 26)
    mooseError("3D connectivity must be 6 or 26.");

  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx)
      {
        if (dx == 0 && dy == 0 && dz == 0)
          continue;
        if (connectivity == 6 && (std::abs(dx) + std::abs(dy) + std::abs(dz) != 1))
          continue;
        offsets.push_back({dz, dy, dx});
      }
  return offsets;
}

/// result[i] = t[i + off] along dim; cells shifted in from outside hold `fill`,
/// or wrap around periodically.
torch::Tensor
shiftTensor(const torch::Tensor & t, int dim, int off, bool wrap, int64_t fill)
{
  if (off == 0)
    return t;
  if (wrap)
    return torch::roll(t, /*shifts=*/-off, /*dims=*/dim);

  auto result = torch::full_like(t, fill);
  const int64_t size = t.size(dim);
  const int64_t n = size - std::abs(off);
  if (n <= 0)
    return result;
  if (off > 0)
    result.narrow(dim, 0, n).copy_(t.narrow(dim, off, n));
  else
    result.narrow(dim, -off, n).copy_(t.narrow(dim, 0, n));
  return result;
}

/// shifted view for a multi-dimensional offset
torch::Tensor
shiftTensorOffset(const torch::Tensor & t,
                  const std::array<int, 3> & off,
                  int spatial_dim,
                  const std::array<bool, 3> & wrap,
                  int64_t fill)
{
  auto result = t;
  for (int d = 0; d < spatial_dim; ++d)
    if (off[d] != 0)
      result = shiftTensor(result, d, off[d], wrap[d], fill);
  return result;
}

/// unique sorted values of a 1D int64 tensor (handles the MPS missing-op fallback)
torch::Tensor
uniqueInt64(const torch::Tensor & values)
{
  auto v = values;
  if (v.is_mps())
    v = v.to(torch::kCPU);
  return std::get<0>(torch::_unique(v, /*sorted=*/true, /*return_inverse=*/false));
}

/// append the unique unordered pairs (min, max) of two equally shaped id tensors;
/// deduplication runs on the device
void
collectUniquePairs(const torch::Tensor & a,
                   const torch::Tensor & b,
                   std::vector<std::pair<int64_t, int64_t>> & pairs)
{
  if (a.numel() == 0)
    return;
  // the selected values may come from an int32 id stack; keys need int64
  const auto a64 = a.to(torch::kInt64);
  const auto b64 = b.to(torch::kInt64);
  const auto lo = torch::minimum(a64, b64);
  const auto hi = torch::maximum(a64, b64);
  const int64_t base = hi.max().item<int64_t>() + 1;
  const auto keys = uniqueInt64(lo * base + hi).to(torch::kCPU).contiguous();
  const auto * pk = keys.data_ptr<int64_t>();
  for (int64_t i = 0; i < keys.numel(); ++i)
    if (pk[i] / base != pk[i] % base)
      pairs.emplace_back(pk[i] / base, pk[i] % base);
}

void
sortUniquePairs(std::vector<std::pair<int64_t, int64_t>> & pairs)
{
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
}

} // namespace

torch::Tensor
applyLabelMap(const torch::Tensor & labels, const std::vector<int64_t> & map)
{
  auto result = torch::full_like(labels, -1);
  if (map.empty())
    return result;

  auto map_cpu = torch::from_blob(const_cast<int64_t *>(map.data()),
                                  {static_cast<int64_t>(map.size())},
                                  torch::TensorOptions().dtype(torch::kInt64))
                     .clone();
  auto map_dev = map_cpu.to(labels.device());
  auto clamped = labels.clamp_min(0);
  auto mapped = map_dev.index({clamped});
  return torch::where(labels >= 0, mapped, result);
}

torch::Tensor
applyLabelMapStack(const torch::Tensor & id_stack, const std::vector<int64_t> & map)
{
  if (!map.empty())
    checkStackType(id_stack.scalar_type(), *std::max_element(map.begin(), map.end()));

  // channel by channel, so that an int32 stack never exists as a whole in int64
  auto result = torch::full_like(id_stack, -1);
  for (int64_t c = 0; c < id_stack.size(-1); ++c)
    result.select(-1, c).copy_(applyLabelMap(id_stack.select(-1, c).to(torch::kInt64), map));
  return result;
}

Geometry
Geometry::serial(const torch::Tensor & spatial_field, const std::array<bool, 3> & periodic_in)
{
  Geometry geom;
  geom.spatial_dim = static_cast<int>(spatial_field.dim());
  for (int d = 0; d < geom.spatial_dim; ++d)
  {
    geom.owned[d] = spatial_field.size(d);
    geom.global[d] = spatial_field.size(d);
  }
  geom.periodic = periodic_in;
  return geom;
}

void
ComponentMoments::pack(double * out) const
{
  out[0] = volume;
  for (int d = 0; d < 3; ++d)
  {
    out[1 + d] = sum[d];
    out[4 + d] = sum_sin[d];
    out[7 + d] = sum_cos[d];
  }
}

void
ComponentMoments::unpack(const double * in)
{
  volume = in[0];
  for (int d = 0; d < 3; ++d)
  {
    sum[d] = in[1 + d];
    sum_sin[d] = in[4 + d];
    sum_cos[d] = in[7 + d];
  }
}

ComponentMoments &
ComponentMoments::operator+=(const ComponentMoments & other)
{
  volume += other.volume;
  for (int d = 0; d < 3; ++d)
  {
    sum[d] += other.sum[d];
    sum_sin[d] += other.sum_sin[d];
    sum_cos[d] += other.sum_cos[d];
  }
  return *this;
}

UnionFind::UnionFind(std::size_t n) : _parent(n), _rank(n, 0)
{
  std::iota(_parent.begin(), _parent.end(), 0);
}

std::size_t
UnionFind::find(std::size_t i)
{
  while (_parent[i] != i)
  {
    _parent[i] = _parent[_parent[i]];
    i = _parent[i];
  }
  return i;
}

void
UnionFind::unite(std::size_t a, std::size_t b)
{
  const auto ra = find(a);
  const auto rb = find(b);
  if (ra == rb)
    return;
  if (_rank[ra] < _rank[rb])
    _parent[ra] = rb;
  else if (_rank[ra] > _rank[rb])
    _parent[rb] = ra;
  else
  {
    _parent[rb] = ra;
    _rank[ra]++;
  }
}

std::vector<torch::Tensor>
computeColorMasks(const torch::Tensor & eta, double threshold)
{
  if (eta.dim() < 2)
    mooseError("eta must have at least 2 dimensions (spatial + order parameter).");

  const int64_t n_colors = eta.size(-1);
  const auto max_result = eta.max(-1);
  const torch::Tensor max_vals = std::get<0>(max_result);
  const torch::Tensor argmax = std::get<1>(max_result);
  const auto above = max_vals > threshold;

  std::vector<torch::Tensor> masks;
  masks.reserve(n_colors);
  for (int64_t c = 0; c < n_colors; ++c)
    masks.push_back((argmax == c) & above);
  return masks;
}

torch::Tensor
computeCellColors(const torch::Tensor & eta, double threshold)
{
  if (eta.dim() < 2)
    mooseError("eta must have at least 2 dimensions (spatial + order parameter).");
  const auto max_result = eta.max(-1);
  const torch::Tensor max_vals = std::get<0>(max_result);
  const torch::Tensor argmax = std::get<1>(max_result);
  return torch::where(max_vals > threshold, argmax, torch::full_like(argmax, -1));
}

namespace
{

/**
 * Connected components of equal non-negative cell color (background -1).
 * Returns for every foreground cell the smallest (flat cell index + 1) of its
 * component, background 0. Each sweep pulls the smallest label from the
 * neighbors of the same color and then follows the labels as pointers to the
 * cell they name (pointer jumping), which converges in far fewer sweeps than
 * the component diameter.
 */
torch::Tensor
propagateMinLabels(const torch::Tensor & cell_color,
                   int connectivity,
                   const std::array<bool, 3> & wrap)
{
  const int spatial_dim = static_cast<int>(cell_color.dim());
  const auto offsets = neighborOffsets(spatial_dim, connectivity);
  const auto foreground = cell_color >= 0;

  auto labels = torch::zeros(cell_color.sizes(), cell_color.options().dtype(torch::kInt64));
  const auto flat = torch::arange(cell_color.numel(), labels.options());
  labels = torch::where(foreground, flat.view(cell_color.sizes()) + 1, labels);

  // neighbors of the same color (fixed during the iteration)
  std::vector<torch::Tensor> same_color;
  same_color.reserve(offsets.size());
  for (const auto & off : offsets)
    same_color.push_back(
        foreground &
        (shiftTensorOffset(cell_color, off, spatial_dim, wrap, /*fill=*/-1) == cell_color));

  bool changed = true;
  while (changed)
  {
    auto updated = labels;
    for (std::size_t i = 0; i < offsets.size(); ++i)
    {
      const auto neighbor = shiftTensorOffset(labels, offsets[i], spatial_dim, wrap, /*fill=*/0);
      updated = torch::where(same_color[i] & (neighbor < updated), neighbor, updated);
    }

    // a label names a cell of the same component whose label is at most as
    // large: replace every label by the label of the cell it names
    for (int jump = 0; jump < 2; ++jump)
    {
      const auto pointed = updated.view({-1}).index({(updated - 1).clamp_min(0).view({-1})});
      updated = torch::where(foreground, pointed.view(updated.sizes()), updated);
    }

    changed = torch::any(updated != labels).item<bool>();
    labels = std::move(updated);
  }
  return labels;
}

/// unique positive labels (ascending) and the label grid compacted to 0..N-1 (background -1)
torch::Tensor
compactLabels(const torch::Tensor & labels, torch::Tensor & unique_cpu)
{
  unique_cpu = torch::Tensor();
  if (labels.numel() == 0 || labels.max().item<int64_t>() == 0)
    return torch::full_like(labels, -1);

  const auto max_label = labels.max().item<int64_t>();
  auto unique = uniqueInt64(labels.view({-1}));
  unique_cpu = unique.masked_select(unique > 0).to(torch::kCPU).contiguous();

  auto map_cpu = torch::full({max_label + 1}, -1, torch::TensorOptions().dtype(torch::kInt64));
  map_cpu.index_put_({unique_cpu}, torch::arange(unique_cpu.numel(), map_cpu.options()));
  const auto map_dev = map_cpu.to(labels.device());
  return torch::where(labels > 0, map_dev.index({labels}), torch::full_like(labels, -1));
}

} // namespace

torch::Tensor
labelConnectedComponents(const torch::Tensor & mask,
                         int connectivity,
                         const std::array<bool, 3> & wrap)
{
  if (!mask.defined())
    mooseError("Mask tensor is undefined.");

  // a mask is a single color
  const auto cell_color = mask.to(torch::kInt64) - 1;
  torch::Tensor unique;
  return compactLabels(propagateMinLabels(cell_color, connectivity, wrap), unique);
}

torch::Tensor
labelColoredComponents(const torch::Tensor & cell_color,
                       int n_colors,
                       int connectivity,
                       const std::array<bool, 3> & wrap,
                       std::vector<int64_t> & offsets,
                       std::vector<int64_t> & counts)
{
  if (!cell_color.defined())
    mooseError("Cell color tensor is undefined.");
  offsets.assign(n_colors, 0);
  counts.assign(n_colors, 0);

  // one labeling pass for all colors
  torch::Tensor unique;
  auto labels = compactLabels(propagateMinLabels(cell_color, connectivity, wrap), unique);
  if (!unique.defined() || unique.numel() == 0)
    return labels;
  const auto n_labels = unique.numel();

  // color of each component, read at the cell that names it
  const auto color_cpu =
      cell_color.reshape({-1}).index({(unique - 1).to(cell_color.device())}).to(torch::kCPU);
  const auto * color = color_cpu.data_ptr<int64_t>();
  for (int64_t l = 0; l < n_labels; ++l)
    counts[color[l]]++;
  for (int c = 1; c < n_colors; ++c)
    offsets[c] = offsets[c - 1] + counts[c - 1];

  // number the components color by color, in ascending order of their first cell
  std::vector<int64_t> next = offsets;
  std::vector<int64_t> renumber(static_cast<std::size_t>(n_labels));
  for (int64_t l = 0; l < n_labels; ++l)
    renumber[l] = next[color[l]]++;
  return applyLabelMap(labels, renumber);
}

torch::Tensor
buildGlobalContiguousLabels(const std::vector<torch::Tensor> & per_color_labels,
                            std::vector<int64_t> & offsets,
                            std::vector<int64_t> & counts)
{
  offsets.assign(per_color_labels.size(), 0);
  counts.assign(per_color_labels.size(), 0);
  if (per_color_labels.empty())
    return torch::Tensor();

  const auto & ref = per_color_labels.front();
  if (!ref.defined())
    mooseError("First per-color label tensor is undefined.");
  const auto shape = ref.sizes();

  torch::Tensor combined = torch::full(shape, -1, ref.options().dtype(torch::kInt64));
  int64_t running_offset = 0;
  for (std::size_t c = 0; c < per_color_labels.size(); ++c)
  {
    const auto & lbl = per_color_labels[c];
    offsets[c] = running_offset;
    if (!lbl.defined())
      continue;
    if (!lbl.sizes().equals(shape))
      mooseError("All per-color label tensors must have identical shapes.");

    auto lbl_i64 = lbl.to(combined.options());
    const int64_t max_lbl = lbl_i64.numel() ? lbl_i64.max().item<int64_t>() : -1;
    if (max_lbl >= 0)
    {
      combined = torch::where(lbl_i64 >= 0, lbl_i64 + running_offset, combined);
      counts[c] = max_lbl + 1;
      running_offset += counts[c];
    }
  }
  return combined;
}

torch::Tensor
expandLabels(const torch::Tensor & labels,
             int steps,
             const std::array<bool, 3> & wrap,
             int spatial_dim)
{
  if (!labels.defined())
    mooseError("Labels tensor is undefined.");
  if (steps <= 0)
    return labels;

  if (spatial_dim < 0)
    spatial_dim = static_cast<int>(labels.dim());
  if (spatial_dim != 2 && spatial_dim != 3)
    mooseError("Labels tensor must have 2 or 3 spatial dimensions.");
  if (labels.dim() < spatial_dim)
    mooseError("Labels tensor has fewer dimensions than the spatial dimension.");

  // id stacks are expanded one channel at a time: the channels are independent
  // and the temporaries of the expansion then have the size of a single channel
  if (labels.dim() == spatial_dim + 1)
  {
    auto result =
        torch::empty(labels.sizes(),
                     labels.options().dtype(labels.scalar_type() == torch::kInt32 ? torch::kInt32
                                                                                  : torch::kInt64));
    for (int64_t c = 0; c < labels.size(-1); ++c)
      result.select(-1, c).copy_(expandLabels(labels.select(-1, c), steps, wrap, spatial_dim));
    return result;
  }

  // breadth-first expansion: cells are claimed by the first label front that
  // reaches them (ties resolved towards the larger id) and never overwritten,
  // so the expanded regions form a (Chebyshev) nearest-grain partition
  // int32 id stacks are expanded in place of their type
  auto current = labels.scalar_type() == torch::kInt32 ? labels : labels.to(torch::kInt64);
  for (int step = 0; step < steps; ++step)
  {
    // separable per-axis max gives the full 3^d neighborhood of the step start
    auto front = current;
    for (int d = 0; d < spatial_dim; ++d)
    {
      const auto up = shiftTensor(front, d, 1, wrap[d], -1);
      const auto down = shiftTensor(front, d, -1, wrap[d], -1);
      front = torch::maximum(torch::maximum(front, up), down);
    }
    current = torch::where(current >= 0, current, front);
  }
  return current;
}

void
checkStackType(torch::Dtype stack_dtype, int64_t max_id)
{
  if (stack_dtype != torch::kInt64 && stack_dtype != torch::kInt32)
    mooseError("The id stack type must be int64 or int32.");
  if (stack_dtype == torch::kInt32 && max_id > std::numeric_limits<int32_t>::max())
    mooseError("Grain id ", max_id, " does not fit into an int32 id stack; use int64.");
}

torch::Tensor
stackColorLabels(const torch::Tensor & grain_ids,
                 const std::vector<int> & grain_colors,
                 int n_colors,
                 torch::Dtype stack_dtype)
{
  if (!grain_ids.defined())
    mooseError("Grain id tensor is undefined.");
  checkStackType(stack_dtype, static_cast<int64_t>(grain_colors.size()));

  std::vector<int64_t> colors(grain_colors.begin(), grain_colors.end());
  const auto cell_color = applyLabelMap(grain_ids, colors);

  auto shape = grain_ids.sizes().vec();
  shape.push_back(n_colors);
  auto stack = torch::empty(shape, grain_ids.options().dtype(stack_dtype));
  const auto background = torch::full_like(grain_ids, -1);
  for (int c = 0; c < n_colors; ++c)
    stack.select(-1, c).copy_(torch::where(cell_color == c, grain_ids, background));
  return stack;
}

std::vector<std::pair<int64_t, int64_t>>
extractStackAdjacencyPairs(const torch::Tensor & id_stack,
                           int spatial_dim,
                           const std::array<bool, 3> & wrap)
{
  std::vector<std::pair<int64_t, int64_t>> pairs;
  if (!id_stack.defined())
    mooseError("Id stack tensor is undefined.");
  if (id_stack.dim() != spatial_dim + 1)
    mooseError("Id stack must have one channel dimension after the spatial dimensions.");

  // half of the full neighborhood suffices (pairs are unordered)
  const auto offsets = neighborOffsets(spatial_dim, spatial_dim == 2 ? 8 : 26);
  for (int64_t c = 0; c < id_stack.size(-1); ++c)
  {
    const auto channel = id_stack.select(-1, c);
    std::vector<torch::Tensor> a, b;
    for (std::size_t i = 0; i < offsets.size() / 2; ++i)
    {
      const auto neighbor = shiftTensorOffset(channel, offsets[i], spatial_dim, wrap, /*fill=*/-1);
      const auto m = (channel >= 0) & (neighbor >= 0) & (channel != neighbor);
      a.push_back(channel.masked_select(m));
      b.push_back(neighbor.masked_select(m));
    }
    collectUniquePairs(torch::cat(a), torch::cat(b), pairs);
  }
  sortUniquePairs(pairs);
  return pairs;
}

std::vector<std::pair<int64_t, int64_t>>
extractProximityPairs(const torch::Tensor & grain_ids, const torch::Tensor & far_stack)
{
  std::vector<std::pair<int64_t, int64_t>> pairs;
  if (!grain_ids.defined() || !far_stack.defined())
    mooseError("Grain id or id stack tensor is undefined.");
  if (far_stack.dim() != grain_ids.dim() + 1)
    mooseError("Id stack must have one channel dimension after the spatial dimensions.");

  // compare in the type of the stack (no int64 copy of an int32 stack)
  const auto owner = grain_ids.to(far_stack.scalar_type());
  for (int64_t c = 0; c < far_stack.size(-1); ++c)
  {
    const auto far = far_stack.select(-1, c);
    const auto m = (owner >= 0) & (far >= 0) & (owner != far);
    collectUniquePairs(owner.masked_select(m), far.masked_select(m), pairs);
  }
  sortUniquePairs(pairs);
  return pairs;
}

std::vector<ComponentMoments>
computeComponentMoments(const torch::Tensor & labels, int64_t n_labels, const Geometry & geom)
{
  if (!labels.defined())
    mooseError("Labels tensor is undefined.");
  const int spatial_dim = static_cast<int>(labels.dim());
  if (spatial_dim != geom.spatial_dim)
    mooseError("Labels dimension does not match geometry.");

  std::vector<ComponentMoments> moments(static_cast<std::size_t>(n_labels));
  if (n_labels == 0)
    return moments;

  // crop to the owned region
  auto owned = labels.to(torch::kInt64);
  for (int d = 0; d < spatial_dim; ++d)
    owned = owned.narrow(d, geom.pad, geom.owned[d]);
  owned = owned.contiguous();

  auto valid = (owned >= 0).reshape({-1});
  if (!valid.any().item<bool>())
    return moments;

  auto idx = owned.reshape({-1}).masked_select(valid);

  // double where supported; MPS only provides single precision
  const auto compute_dtype = labels.is_mps() ? torch::kFloat : torch::kDouble;
  const auto opts = torch::TensorOptions().dtype(compute_dtype).device(labels.device());

  auto volumes = torch::bincount(idx, {}, n_labels).to(torch::kCPU).to(torch::kDouble);

  std::array<torch::Tensor, 3> lin_sums;
  std::array<torch::Tensor, 3> sin_sums;
  std::array<torch::Tensor, 3> cos_sums;

  // global coordinates of the owned cells
  std::vector<torch::Tensor> axes;
  for (int d = 0; d < spatial_dim; ++d)
    axes.push_back(torch::arange(geom.owned[d], opts) + static_cast<double>(geom.global_begin[d]));
  auto grids = torch::meshgrid(axes, "ij");

  for (int d = 0; d < spatial_dim; ++d)
  {
    auto coords = grids[d].reshape({-1}).masked_select(valid);
    auto lin = torch::zeros({n_labels}, opts);
    lin.scatter_add_(0, idx, coords);
    lin_sums[d] = lin.to(torch::kCPU).to(torch::kDouble);

    if (geom.periodic[d] && geom.global[d] > 0)
    {
      auto theta = coords * (2.0 * pi / static_cast<double>(geom.global[d]));
      auto ss = torch::zeros({n_labels}, opts);
      auto sc = torch::zeros({n_labels}, opts);
      ss.scatter_add_(0, idx, torch::sin(theta));
      sc.scatter_add_(0, idx, torch::cos(theta));
      sin_sums[d] = ss.to(torch::kCPU).to(torch::kDouble);
      cos_sums[d] = sc.to(torch::kCPU).to(torch::kDouble);
    }
  }

  const auto * vol_ptr = volumes.data_ptr<double>();
  for (int64_t i = 0; i < n_labels; ++i)
  {
    auto & m = moments[static_cast<std::size_t>(i)];
    m.volume = vol_ptr[i];
    for (int d = 0; d < spatial_dim; ++d)
    {
      m.sum[d] = lin_sums[d].data_ptr<double>()[i];
      if (geom.periodic[d] && geom.global[d] > 0)
      {
        m.sum_sin[d] = sin_sums[d].data_ptr<double>()[i];
        m.sum_cos[d] = cos_sums[d].data_ptr<double>()[i];
      }
    }
  }
  return moments;
}

std::vector<std::pair<int64_t, int64_t>>
detectSeamEquivalences(const torch::Tensor & pre, const torch::Tensor & post, const Geometry & geom)
{
  std::vector<std::pair<int64_t, int64_t>> pairs;
  if (geom.pad <= 0)
    return pairs;
  if (!pre.sizes().equals(post.sizes()))
    mooseError("Pre- and post-exchange label grids must have identical shapes.");

  // mask covering only the halo region
  auto halo_mask = torch::ones(pre.sizes(), pre.options().dtype(torch::kBool));
  auto interior = halo_mask;
  for (int d = 0; d < geom.spatial_dim; ++d)
    interior = interior.narrow(d, geom.pad, geom.owned[d]);
  interior.fill_(false);

  auto m = halo_mask & (pre >= 0) & (post >= 0) & (pre != post);
  if (!m.any().item<bool>())
    return pairs;

  collectUniquePairs(pre.masked_select(m), post.masked_select(m), pairs);
  sortUniquePairs(pairs);
  return pairs;
}

std::vector<int64_t>
mergeLabels(int64_t n_labels,
            const std::vector<std::pair<int64_t, int64_t>> & equivalences,
            int64_t & n_grains)
{
  std::vector<int64_t> label_to_grain(static_cast<std::size_t>(n_labels), -1);
  n_grains = 0;
  if (n_labels == 0)
    return label_to_grain;

  UnionFind uf(static_cast<std::size_t>(n_labels));
  for (const auto & [a, b] : equivalences)
  {
    if (a < 0 || b < 0 || a >= n_labels || b >= n_labels)
      mooseError("Equivalence pair (", a, ", ", b, ") out of label range [0, ", n_labels, ").");
    uf.unite(static_cast<std::size_t>(a), static_cast<std::size_t>(b));
  }

  // assign grain ids in order of the smallest label in each set (deterministic)
  std::vector<int64_t> root_to_grain(static_cast<std::size_t>(n_labels), -1);
  for (int64_t l = 0; l < n_labels; ++l)
  {
    const auto root = uf.find(static_cast<std::size_t>(l));
    if (root_to_grain[root] < 0)
      root_to_grain[root] = n_grains++;
    label_to_grain[l] = root_to_grain[root];
  }
  return label_to_grain;
}

std::vector<GrainMeta>
finalizeGrains(const std::vector<ComponentMoments> & label_moments,
               const std::vector<int64_t> & label_to_grain,
               const std::vector<int> & label_color,
               int64_t n_grains,
               const Geometry & geom)
{
  if (label_moments.size() != label_to_grain.size() || label_moments.size() != label_color.size())
    mooseError("Label moments, grain map, and color map must have the same length.");

  std::vector<ComponentMoments> grain_moments(static_cast<std::size_t>(n_grains));
  std::vector<GrainMeta> grains(static_cast<std::size_t>(n_grains));
  for (auto & g : grains)
    g.color = -1;

  for (std::size_t l = 0; l < label_moments.size(); ++l)
  {
    const auto gid = label_to_grain[l];
    if (gid < 0 || gid >= n_grains)
      mooseError("Invalid grain id ", gid, " for label ", l, ".");
    grain_moments[gid] += label_moments[l];

    auto & g = grains[gid];
    if (g.color < 0)
      g.color = label_color[l];
    else if (g.color != label_color[l])
      mooseError("Merged labels disagree on the detected order parameter (grain ",
                 gid,
                 ": ",
                 g.color,
                 " vs ",
                 label_color[l],
                 ").");
  }

  for (int64_t gid = 0; gid < n_grains; ++gid)
  {
    auto & g = grains[gid];
    const auto & m = grain_moments[gid];
    g.grain_id = gid;
    g.new_color = g.color;
    g.volume = static_cast<int64_t>(std::llround(m.volume));
    if (m.volume <= 0.0)
      continue;

    for (int d = 0; d < geom.spatial_dim; ++d)
    {
      const double L = static_cast<double>(geom.global[d]);
      if (geom.periodic[d] && L > 0)
      {
        // volume-weighted circular mean; degenerates only for grains that span
        // the dimension nearly uniformly, where we fall back to the linear mean
        const double r = std::hypot(m.sum_sin[d], m.sum_cos[d]) / m.volume;
        if (r > 1e-9)
        {
          double angle = std::atan2(m.sum_sin[d], m.sum_cos[d]);
          if (angle < 0)
            angle += 2.0 * pi;
          g.centroid[d] = angle / (2.0 * pi) * L;
        }
        else
          g.centroid[d] = std::fmod(m.sum[d] / m.volume + L, L);
      }
      else
        g.centroid[d] = m.sum[d] / m.volume;
    }
  }
  return grains;
}

std::vector<int64_t>
computeComponentMinIndex(const torch::Tensor & labels, int64_t n_labels, const Geometry & geom)
{
  std::vector<int64_t> result(static_cast<std::size_t>(n_labels),
                              std::numeric_limits<int64_t>::max());
  if (n_labels == 0)
    return result;
  const int spatial_dim = geom.spatial_dim;

  // owned region; scatter_reduce is not available for int64 on MPS
  auto owned = labels.to(torch::kInt64);
  for (int d = 0; d < spatial_dim; ++d)
    owned = owned.narrow(d, geom.pad, geom.owned[d]);
  if (owned.is_mps())
    owned = owned.to(torch::kCPU);
  owned = owned.contiguous();

  // global row-major cell index
  const auto opts = torch::TensorOptions().dtype(torch::kInt64).device(owned.device());
  auto index = torch::zeros(owned.sizes(), opts);
  for (int d = 0; d < spatial_dim; ++d)
  {
    std::vector<int64_t> shape(spatial_dim, 1);
    shape[d] = geom.owned[d];
    index = index * geom.global[d] +
            (torch::arange(geom.owned[d], opts) + geom.global_begin[d]).view(shape);
  }

  const auto valid = (owned >= 0).reshape({-1});
  const auto idx = owned.reshape({-1}).masked_select(valid);
  if (idx.numel() == 0)
    return result;
  const auto values = index.reshape({-1}).masked_select(valid);

  auto mins = torch::full({n_labels}, std::numeric_limits<int64_t>::max(), opts);
  mins = mins.scatter_reduce(0, idx, values, "amin", /*include_self=*/true).to(torch::kCPU);
  const auto * ptr = mins.data_ptr<int64_t>();
  std::copy(ptr, ptr + n_labels, result.begin());
  return result;
}

std::vector<int64_t>
sortGrainsByMinIndex(std::vector<int64_t> & label_to_grain,
                     const std::vector<int64_t> & label_min_index,
                     int64_t n_grains)
{
  if (label_to_grain.size() != label_min_index.size())
    mooseError("Label map and label minimum index must have the same length.");

  std::vector<int64_t> grain_min(static_cast<std::size_t>(n_grains),
                                 std::numeric_limits<int64_t>::max());
  for (std::size_t l = 0; l < label_to_grain.size(); ++l)
    grain_min[label_to_grain[l]] = std::min(grain_min[label_to_grain[l]], label_min_index[l]);

  std::vector<int64_t> order(static_cast<std::size_t>(n_grains));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(),
                   order.end(),
                   [&](int64_t a, int64_t b) { return grain_min[a] < grain_min[b]; });

  std::vector<int64_t> new_id(static_cast<std::size_t>(n_grains));
  std::vector<int64_t> sorted_min(static_cast<std::size_t>(n_grains));
  for (int64_t i = 0; i < n_grains; ++i)
  {
    new_id[order[i]] = i;
    sorted_min[i] = grain_min[order[i]];
  }
  for (auto & g : label_to_grain)
    g = new_id[g];
  return sorted_min;
}

std::vector<Overlap>
computeOverlaps(const torch::Tensor & current_ids, const torch::Tensor & previous_ids)
{
  std::vector<Overlap> overlaps;
  if (!current_ids.defined() || !previous_ids.defined())
    return overlaps;
  if (!current_ids.sizes().equals(previous_ids.sizes()))
    mooseError("Current and previous grain id grids must have identical shapes.");

  const auto m = (current_ids >= 0) & (previous_ids >= 0);
  auto cur = current_ids.masked_select(m);
  if (cur.numel() == 0)
    return overlaps;
  auto prev = previous_ids.masked_select(m);

  const int64_t base = prev.max().item<int64_t>() + 1;
  auto keys = cur * base + prev;
  if (keys.is_mps())
    keys = keys.to(torch::kCPU);
  const auto unique =
      torch::_unique2(keys, /*sorted=*/true, /*return_inverse=*/false, /*return_counts=*/true);
  const auto values = std::get<0>(unique).to(torch::kCPU).contiguous();
  const auto counts = std::get<2>(unique).to(torch::kCPU).contiguous();
  const auto * pv = values.data_ptr<int64_t>();
  const auto * pc = counts.data_ptr<int64_t>();
  overlaps.reserve(values.numel());
  for (int64_t i = 0; i < values.numel(); ++i)
    overlaps.push_back({pv[i] / base, pv[i] % base, pc[i]});
  return overlaps;
}

std::vector<Overlap>
mergeOverlaps(std::vector<Overlap> overlaps)
{
  std::sort(overlaps.begin(),
            overlaps.end(),
            [](const Overlap & a, const Overlap & b)
            { return std::tie(a.current, a.previous) < std::tie(b.current, b.previous); });
  std::vector<Overlap> merged;
  for (const auto & o : overlaps)
    if (!merged.empty() && merged.back().current == o.current &&
        merged.back().previous == o.previous)
      merged.back().count += o.count;
    else
      merged.push_back(o);
  return merged;
}

std::vector<int64_t>
mutualNearestMatches(const std::vector<GrainMeta> & previous,
                     const std::vector<GrainMeta> & current,
                     const GrainRemapOptions & options,
                     const Geometry & geom)
{
  std::vector<int64_t> matches(current.size(), -1);
  if (current.empty() || previous.empty())
    return matches;

  const auto distance = [&](const GrainMeta & a, const GrainMeta & b)
  {
    double dist2 = 0.0;
    for (int d = 0; d < geom.spatial_dim; ++d)
    {
      double dd = std::abs(a.centroid[d] - b.centroid[d]);
      const double L = static_cast<double>(geom.global[d]);
      if (geom.periodic[d] && L > 0)
        dd = std::min(dd, L - dd);
      dist2 += dd * dd;
    }
    return std::sqrt(dist2);
  };

  const auto volume_compatible = [&](const GrainMeta & a, const GrainMeta & b)
  {
    if (options.tracking_volume_ratio <= 0)
      return true;
    const double lo = static_cast<double>(std::min(a.volume, b.volume));
    const double hi = static_cast<double>(std::max(a.volume, b.volume));
    return lo > 0 && hi / lo <= options.tracking_volume_ratio;
  };

  std::vector<int64_t> best_prev(current.size(), -1);
  std::vector<double> best_prev_dist(current.size(), std::numeric_limits<double>::max());
  std::vector<int64_t> best_curr(previous.size(), -1);
  std::vector<double> best_curr_dist(previous.size(), std::numeric_limits<double>::max());

  for (std::size_t i = 0; i < current.size(); ++i)
    for (std::size_t j = 0; j < previous.size(); ++j)
    {
      const double dist = distance(current[i], previous[j]);
      if (dist < best_prev_dist[i])
      {
        best_prev_dist[i] = dist;
        best_prev[i] = static_cast<int64_t>(j);
      }
      if (dist < best_curr_dist[j])
      {
        best_curr_dist[j] = dist;
        best_curr[j] = static_cast<int64_t>(i);
      }
    }

  for (std::size_t i = 0; i < current.size(); ++i)
  {
    const auto p = best_prev[i];
    const bool mutual = p >= 0 && best_curr[p] == static_cast<int64_t>(i);
    if (mutual && best_prev_dist[i] <= options.tracking_tolerance &&
        volume_compatible(current[i], previous[p]))
      matches[i] = p;
  }
  return matches;
}

std::vector<int64_t>
matchPersistentGrains(const std::vector<GrainMeta> & previous,
                      std::vector<GrainMeta> & current,
                      const GrainRemapOptions & options,
                      const Geometry & geom,
                      int64_t first_new_id)
{
  std::vector<int64_t> persistent(current.size(), -1);
  const auto matches = mutualNearestMatches(previous, current, options, geom);

  int64_t next_persistent = first_new_id;
  for (const auto & g : previous)
    next_persistent = std::max(next_persistent, g.persistent_id + 1);

  for (std::size_t i = 0; i < current.size(); ++i)
  {
    const auto p = matches[i];
    if (p >= 0)
      persistent[i] = previous[p].persistent_id >= 0 ? previous[p].persistent_id : p;
    else
      persistent[i] = next_persistent++;
    current[i].persistent_id = persistent[i];
  }
  return persistent;
}

void
matchByOverlap(const std::vector<GrainMeta> & previous,
               std::vector<GrainMeta> & current,
               const std::vector<Overlap> & overlaps,
               const GrainRemapOptions & options,
               const Geometry & geom,
               int64_t & next_id,
               std::vector<GrainEvent> & events)
{
  events.clear();
  const auto n = static_cast<int64_t>(current.size());

  // never reuse an id
  std::map<int64_t, std::size_t> previous_index;
  for (std::size_t j = 0; j < previous.size(); ++j)
  {
    next_id = std::max(next_id, previous[j].persistent_id + 1);
    previous_index[previous[j].persistent_id] = j;
  }
  for (const auto & o : overlaps)
    next_id = std::max(next_id, o.previous + 1);

  // candidate previous id of each current grain: the one it shares most cells
  // with (ties towards the smaller previous id)
  std::vector<int64_t> candidate(n, -1), candidate_count(n, 0);
  // the current grain each previous id shares most cells with (ties towards the smaller index)
  std::map<int64_t, std::pair<int64_t, int64_t>> top_current; // previous id -> (count, current)
  for (const auto & o : overlaps)
  {
    if (o.current < 0 || o.current >= n)
      mooseError("Overlap entry refers to grain ", o.current, " outside [0, ", n, ").");
    if (o.count > candidate_count[o.current] ||
        (o.count == candidate_count[o.current] && o.previous < candidate[o.current]))
    {
      candidate[o.current] = o.previous;
      candidate_count[o.current] = o.count;
    }
    auto it = top_current.find(o.previous);
    if (it == top_current.end() || o.count > it->second.first ||
        (o.count == it->second.first && o.current < it->second.second))
      top_current[o.previous] = {o.count, o.current};
  }

  // a previous id is kept by its candidate with the largest overlap
  std::map<int64_t, int64_t> keeper; // previous id -> current
  for (int64_t i = 0; i < n; ++i)
    if (candidate[i] >= 0)
    {
      auto it = keeper.find(candidate[i]);
      if (it == keeper.end() || candidate_count[i] > candidate_count[it->second])
        keeper[candidate[i]] = i;
    }

  // centroid fallback for current grains without any overlap, against the
  // previous grains that overlap nothing
  std::vector<GrainMeta> lost_previous, new_current;
  std::vector<int64_t> new_current_index;
  for (const auto & g : previous)
    if (top_current.count(g.persistent_id) == 0)
      lost_previous.push_back(g);
  for (int64_t i = 0; i < n; ++i)
    if (candidate[i] < 0)
    {
      new_current.push_back(current[i]);
      new_current_index.push_back(i);
    }
  std::vector<int64_t> fallback(n, -1);
  const auto fallback_matches = mutualNearestMatches(lost_previous, new_current, options, geom);
  for (std::size_t k = 0; k < new_current.size(); ++k)
    if (fallback_matches[k] >= 0)
      fallback[new_current_index[k]] = lost_previous[fallback_matches[k]].persistent_id;

  // assign ids; new ids are issued in ascending order of the grain index
  for (int64_t i = 0; i < n; ++i)
  {
    auto & g = current[i];
    g.parent_id = -1;
    int64_t inherited = -1;
    if (candidate[i] >= 0 && keeper[candidate[i]] == i)
      inherited = candidate[i];
    else if (fallback[i] >= 0)
      inherited = fallback[i];

    if (inherited >= 0)
    {
      g.persistent_id = inherited;
      const auto it = previous_index.find(inherited);
      if (it != previous_index.end())
        g.parent_id = previous[it->second].parent_id;
    }
    else
    {
      g.persistent_id = next_id++;
      if (candidate[i] >= 0)
      {
        g.parent_id = candidate[i];
        events.push_back({GrainEvent::SPLIT, g.persistent_id, g.parent_id});
      }
      else
        events.push_back({GrainEvent::NUCLEATED, g.persistent_id, -1});
    }
  }

  // fate of the previous ids that did not survive
  std::set<int64_t> surviving, lost;
  for (const auto & g : current)
    surviving.insert(g.persistent_id);
  for (const auto & g : previous)
    if (surviving.count(g.persistent_id) == 0)
      lost.insert(g.persistent_id);
  for (const auto & [p, top] : top_current)
    if (surviving.count(p) == 0)
      lost.insert(p);
  for (const auto p : lost)
  {
    const auto it = top_current.find(p);
    if (it != top_current.end())
      events.push_back({GrainEvent::ABSORBED, p, current[it->second.second].persistent_id});
    else
      events.push_back({GrainEvent::VANISHED, p, -1});
  }
}

std::vector<std::vector<int64_t>>
buildAdjacencyLists(int64_t n_grains, const std::vector<std::pair<int64_t, int64_t>> & pairs)
{
  std::vector<std::vector<int64_t>> adjacency(static_cast<std::size_t>(n_grains));
  for (const auto & [a, b] : pairs)
  {
    if (a < 0 || b < 0 || a >= n_grains || b >= n_grains)
      mooseError("Adjacency pair (", a, ", ", b, ") out of grain range [0, ", n_grains, ").");
    adjacency[a].push_back(b);
    adjacency[b].push_back(a);
  }
  return adjacency;
}

std::vector<int>
greedyRecolor(const std::vector<std::vector<int64_t>> & adjacency,
              const std::vector<int> & initial_colors,
              int n_colors,
              const std::vector<int64_t> & order,
              std::vector<int64_t> & conflicts,
              unsigned int max_passes)
{
  if (adjacency.size() != initial_colors.size())
    mooseError("Adjacency size and color vector size must match.");
  if (order.size() != adjacency.size())
    mooseError("Order vector size must match the number of grains.");

  std::vector<int> colors = initial_colors;
  conflicts.clear();

  for (unsigned int pass = 0; pass < max_passes; ++pass)
  {
    bool changed = false;
    for (const auto idx : order)
    {
      std::set<int> neighbor_colors;
      for (const auto n : adjacency[idx])
        neighbor_colors.insert(colors[n]);

      if (neighbor_colors.count(colors[idx]) == 0)
        continue;

      for (int c = 0; c < n_colors; ++c)
        if (neighbor_colors.count(c) == 0)
        {
          colors[idx] = c;
          changed = true;
          break;
        }
    }
    if (!changed)
      break;
  }

  // report remaining conflicts
  for (std::size_t idx = 0; idx < adjacency.size(); ++idx)
    for (const auto n : adjacency[idx])
      if (colors[n] == colors[idx])
      {
        conflicts.push_back(static_cast<int64_t>(idx));
        break;
      }

  return colors;
}

std::vector<std::pair<int64_t, int64_t>>
proximityPairs(const torch::Tensor & grain_ids,
               const torch::Tensor & id_stack,
               int halo_width,
               int spatial_dim,
               const std::array<bool, 3> & wrap,
               int64_t pad)
{
  if (pad > 0 && pad < 2 * halo_width + 1)
    mooseError("The ghost ring must be at least 2*halo_width+1 cells wide.");

  // view of the owned region plus `keep` ring layers
  const auto crop = [&](const torch::Tensor & t, int64_t keep)
  {
    auto view = t;
    if (pad > 0)
      for (int d = 0; d < spatial_dim; ++d)
        view = view.narrow(d, pad - keep, t.size(d) - 2 * (pad - keep));
    return view;
  };

  // same color: footprints expanded by halo_width touch (gap <= 2*halo_width).
  // The first ring layer is exact after the local expansion and covers the
  // pairs straddling the owned region boundary.
  auto pairs = extractStackAdjacencyPairs(crop(id_stack, pad > 0 ? 1 : 0), spatial_dim, wrap);

  // any color: a footprint expanded by 2*halo_width+1 reaches the other grain's
  // own cells (gap <= 2*halo_width); exact in the owned region
  // (one channel at a time, the further expanded stack is never held as a whole)
  const auto owned_ids = crop(grain_ids, 0);
  for (int64_t c = 0; c < id_stack.size(-1); ++c)
  {
    const auto far = expandLabels(id_stack.select(-1, c), halo_width + 1, wrap, spatial_dim);
    const auto cross = extractProximityPairs(owned_ids, crop(far, 0).unsqueeze(-1));
    pairs.insert(pairs.end(), cross.begin(), cross.end());
  }
  sortUniquePairs(pairs);
  return pairs;
}

namespace
{

/// cells of one id stack channel whose grain moves to another channel
struct ChannelMove
{
  int64_t channel;
  torch::Tensor rows; ///< flat cell indices
  torch::Tensor dest; ///< destination channel per row
};

std::vector<ChannelMove>
findChannelMoves(const torch::Tensor & flat_ids, const std::vector<int> & new_colors)
{
  std::vector<ChannelMove> moves;
  const auto n_colors = flat_ids.size(-1);
  if (new_colors.empty())
    return moves;

  std::vector<int64_t> cn_vec(new_colors.begin(), new_colors.end());
  const auto cn_map = torch::from_blob(cn_vec.data(),
                                       {static_cast<int64_t>(cn_vec.size())},
                                       torch::TensorOptions().dtype(torch::kInt64))
                          .clone()
                          .to(flat_ids.device());

  for (int64_t c = 0; c < n_colors; ++c)
  {
    // one channel at a time as int64 (index tensors must be int64)
    const auto ids = flat_ids.select(1, c).to(torch::kInt64);
    const auto cn = cn_map.index({ids.clamp_min(0)});
    const auto rows = torch::nonzero((ids >= 0) & (cn != c) & (cn >= 0) & (cn < n_colors)).view(-1);
    if (rows.numel() == 0)
      continue;
    moves.push_back({c, rows, cn.index({rows})});
  }
  return moves;
}

} // namespace

void
remapOrderParameterStack(torch::Tensor & eta,
                         const torch::Tensor & id_stack,
                         const std::vector<int> & new_colors)
{
  if (!eta.sizes().equals(id_stack.sizes()))
    mooseError("The order parameter field and the id stack must have identical shapes.");

  const auto n_colors = eta.size(-1);
  const auto moves = findChannelMoves(id_stack.reshape({-1, n_colors}), new_colors);
  if (moves.empty())
    return;

  auto work = eta.contiguous();
  auto view = work.view({-1, n_colors});

  // all moves are simultaneous: read every source, clear every source, then
  // max-combine into the destinations
  std::vector<torch::Tensor> values;
  values.reserve(moves.size());
  for (const auto & mv : moves)
    values.push_back(view.select(1, mv.channel).index({mv.rows}));
  for (std::size_t i = 0; i < moves.size(); ++i)
    view.select(1, moves[i].channel).index_put_({moves[i].rows}, torch::zeros_like(values[i]));
  for (std::size_t i = 0; i < moves.size(); ++i)
  {
    const auto dest = view.index({moves[i].rows, moves[i].dest});
    view.index_put_({moves[i].rows, moves[i].dest}, torch::maximum(dest, values[i]));
  }

  if (!work.is_same(eta))
    eta.copy_(work);
}

torch::Tensor
remapIdStack(const torch::Tensor & id_stack, const std::vector<int> & new_colors)
{
  const auto n_colors = id_stack.size(-1);
  auto result = id_stack.reshape({-1, n_colors}).clone();
  const auto moves = findChannelMoves(result, new_colors);

  std::vector<torch::Tensor> values;
  values.reserve(moves.size());
  for (const auto & mv : moves)
    values.push_back(result.select(1, mv.channel).index({mv.rows}));
  for (std::size_t i = 0; i < moves.size(); ++i)
    result.select(1, moves[i].channel).index_put_({moves[i].rows}, torch::full_like(values[i], -1));
  for (std::size_t i = 0; i < moves.size(); ++i)
    result.index_put_({moves[i].rows, moves[i].dest}, values[i]);

  return result.view(id_stack.sizes());
}

RemapResult
runRemapStep(torch::Tensor & eta,
             const GrainRemapOptions & options_in,
             const std::vector<GrainMeta> & previous_grains,
             const torch::Tensor & previous_ids,
             int64_t * next_id)
{
  RemapResult result;
  if (eta.dim() < 3)
    mooseError("eta must have at least two spatial dimensions plus the order parameter "
               "dimension.");

  const int spatial_dim = static_cast<int>(eta.dim()) - 1;
  const int n_colors = static_cast<int>(eta.size(-1));

  auto options = options_in;
  if (options.connectivity == 0)
    options.connectivity = GrainRemapOptions::defaultConnectivity(spatial_dim);

  Geometry geom;
  geom.spatial_dim = spatial_dim;
  for (int d = 0; d < spatial_dim; ++d)
  {
    geom.owned[d] = eta.size(d);
    geom.global[d] = eta.size(d);
  }
  geom.periodic = options.wrap;

  // detection and labeling (all colors in one pass)
  std::vector<int64_t> offsets, counts;
  auto combined = labelColoredComponents(computeCellColors(eta, options.threshold),
                                         n_colors,
                                         options.connectivity,
                                         options.wrap,
                                         offsets,
                                         counts);
  const int64_t n_labels = std::accumulate(counts.begin(), counts.end(), int64_t(0));

  result.grain_ids =
      combined.defined()
          ? combined
          : torch::full(eta.sizes().slice(0, spatial_dim), -1, eta.options().dtype(torch::kInt64));
  if (n_labels == 0)
    return result;

  std::vector<int> label_color(static_cast<std::size_t>(n_labels));
  for (int c = 0; c < n_colors; ++c)
    for (int64_t l = 0; l < counts[c]; ++l)
      label_color[offsets[c] + l] = c;

  // moments and grain aggregation (serial: labels are already global, wrap is
  // handled inside the labeling, so there are no seam equivalences)
  const auto moments = computeComponentMoments(combined, n_labels, geom);
  int64_t n_grains = 0;
  auto label_to_grain = mergeLabels(n_labels, {}, n_grains);
  const auto grain_min_index = sortGrainsByMinIndex(
      label_to_grain, computeComponentMinIndex(combined, n_labels, geom), n_grains);
  auto grains = finalizeGrains(moments, label_to_grain, label_color, n_grains, geom);
  for (int64_t g = 0; g < n_grains; ++g)
    grains[g].min_index = grain_min_index[g];

  // dense grain id grid in canonical order
  auto grain_ids = applyLabelMap(combined, label_to_grain);
  result.grain_ids = grain_ids;

  // persistence tracking
  int64_t local_next_id = 0;
  matchByOverlap(previous_grains,
                 grains,
                 computeOverlaps(grain_ids, previous_ids),
                 options,
                 geom,
                 next_id ? *next_id : local_next_id,
                 result.events);
  std::vector<int64_t> persistent_map(grains.size());
  for (std::size_t i = 0; i < grains.size(); ++i)
    persistent_map[i] = grains[i].persistent_id;
  result.persistent_ids = applyLabelMap(grain_ids, persistent_map);

  // proximity graph on the per-color id stack
  std::vector<int> grain_colors(grains.size());
  for (std::size_t i = 0; i < grains.size(); ++i)
    grain_colors[i] = grains[i].color;
  auto id_stack =
      expandLabels(stackColorLabels(grain_ids, grain_colors, n_colors, options.stack_dtype),
                   options.halo_width,
                   options.wrap,
                   spatial_dim);
  const auto pairs =
      proximityPairs(grain_ids, id_stack, options.halo_width, spatial_dim, options.wrap);
  const auto adjacency = buildAdjacencyLists(n_grains, pairs);

  // recolor, processing large grains first
  std::vector<int> initial_colors(grains.size());
  for (std::size_t i = 0; i < grains.size(); ++i)
    initial_colors[i] = grains[i].color;
  std::vector<int64_t> order(grains.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(),
            order.end(),
            [&](int64_t a, int64_t b)
            {
              if (grains[a].volume != grains[b].volume)
                return grains[a].volume > grains[b].volume;
              return a < b;
            });
  const auto new_colors =
      greedyRecolor(adjacency, initial_colors, n_colors, order, result.conflicts);

  for (std::size_t i = 0; i < grains.size(); ++i)
  {
    grains[i].new_color = new_colors[i];
    if (new_colors[i] != grains[i].color)
      result.remapped_grains.push_back(static_cast<int64_t>(i));
  }

  // move recolored grains (only their dilated footprint is touched)
  if (!result.remapped_grains.empty())
  {
    remapOrderParameterStack(eta, id_stack, new_colors);
    id_stack = remapIdStack(id_stack, new_colors);
  }
  result.id_stack = id_stack;

  result.grains = std::move(grains);
  return result;
}

} // namespace GrainRemap
