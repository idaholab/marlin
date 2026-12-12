/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "SolidMask.h"
#include "MooseError.h"
#include "GridHelpers.h"
#include "MarlinUtils.h"

#include "libmesh/int_range.h"

void
SolidMask::attach(const torch::Tensor & media, const torch::Tensor & media_owned)
{
  _active = true;
  _media = media;
  _media_owned = media_owned;
}

void
SolidMask::build()
{
  if (!_active)
    return;
  _solid = (_media_owned == 0);
  _solid_index = torch::nonzero(_solid.flatten()).squeeze(1);
}

void
SolidMask::fill(torch::Tensor & t, int node, Real value) const
{
  if (!_active)
    return;

  // the cached _solid/_solid_index are built for the solid marker 0 only; any other marker
  // (e.g. solid_values = '0 2' for one fluid of a multi-fluid media) needs its own mask
  const bool cached = node == 0 && _solid.defined();

  // fast path for contiguous tensors over the owned nodes: fill only the solid rows, so the cost
  // scales with the number of solid nodes instead of every entry of t
  if (cached && _solid_index.defined() && t.is_contiguous() && t.dim() >= _solid.dim() &&
      t.sizes().slice(0, _solid.dim()) == _solid.sizes())
  {
    t.view({_solid.numel(), -1}).index_fill_(0, _solid_index, value);
    return;
  }

  const auto solid = cached ? _solid : (_media_owned == node);

  // broadcast the mask over the trailing (component) axes of t
  auto mask = solid;
  while (mask.dim() < t.dim())
    mask = mask.unsqueeze(-1);
  t.masked_fill_(mask, value);
}

void
SolidMask::fill(torch::Tensor & t,
                const std::vector<int> & nodes,
                const std::vector<Real> & values) const
{
  if (!_active)
    return;

  if (!values.empty() && values.size() != nodes.size())
    mooseError("SolidMask::fill: 'values' must be empty or the same size as 'nodes'.");

  // fill with the matching value, or zero when no values are given
  for (const auto i : index_range(nodes))
    fill(t, nodes[i], values.empty() ? 0.0 : values[i]);
}

const torch::Tensor &
SolidMask::wallLayer(unsigned int dim,
                     const std::array<bool, 3> & periodic,
                     bool parallel,
                     unsigned int ghost) const
{
  if (_wall_layer.defined())
    return _wall_layer;
  if (!_active)
    mooseError("SolidMask::wallLayer: the problem has no media buffer.");

  _wall_layer = _media.clone();

  // In parallel there are ghost layers, so use no padding (consume the ghosts)
  int p = parallel ? 0 : 1;

  // [x, y, z] (a unit z axis in 2D)
  auto mesh = dim == 2 ? _wall_layer.unsqueeze(2) : _wall_layer;
  auto zeros_mask = (mesh == 0).to(MooseTensor::floatTensorOptions());
  zeros_mask = zeros_mask.unsqueeze(0).unsqueeze(0);

  // In serial there are no ghost layers, so wrap the mask around periodic directions. Zero
  // padding would miss solids that neighbor a fluid cell only across a periodic face, leaving
  // those cells without bounce-back while streaming still wraps around.
  if (p == 1)
  {
    // z_lo, z_hi, y_lo, y_hi, x_lo, x_hi
    std::vector<int64_t> pad(6, 0);
    for (const auto d : make_range(dim))
      if (periodic[d])
        pad[4 - 2 * d] = pad[5 - 2 * d] = 1;
    zeros_mask = torch::nn::functional::pad(
        zeros_mask, torch::nn::functional::PadFuncOptions(pad).mode(torch::kCircular));
    for (const auto d : make_range(dim))
      if (!periodic[d])
      {
        std::vector<int64_t> zpad(6, 0);
        zpad[4 - 2 * d] = zpad[5 - 2 * d] = 1;
        zeros_mask =
            torch::nn::functional::pad(zeros_mask, torch::nn::functional::PadFuncOptions(zpad));
      }
    p = 0;
  }

  torch::Tensor has_zero_neighbor;
  if (dim == 2)
    has_zero_neighbor = torch::max_pool3d(zeros_mask, {3, 3, 1}, {1, 1, 1}, {p, p, 0});
  else if (dim == 3)
    has_zero_neighbor = torch::max_pool3d(zeros_mask, {3, 3, 3}, {1, 1, 1}, {p, p, p});
  else
    mooseError("Domain dimension not supported.");

  has_zero_neighbor = has_zero_neighbor.squeeze(0).squeeze(0);

  // Align the views
  auto owned_mesh = parallel ? ::ownedView(mesh, dim, ghost) : mesh;

  auto boundary_mask = (owned_mesh > 0) & (has_zero_neighbor > 0);
  owned_mesh.copy_(torch::where(boundary_mask, torch::full_like(owned_mesh, -1), owned_mesh));
  return _wall_layer;
}

const std::vector<torch::indexing::TensorIndex> &
SolidMask::index(int node,
                 unsigned int dim,
                 const std::array<bool, 3> & periodic,
                 bool parallel,
                 unsigned int ghost) const
{
  if (const auto it = _index.find(node); it != _index.end())
    return it->second;

  // the wall layer is marked in a copy of the media; any other node is read from the media
  const auto & media = node == -1 ? wallLayer(dim, periodic, parallel, ghost) : _media;
  auto owned = ::ownedView(dim == 2 ? media.unsqueeze(2) : media, dim, ghost);

  const auto idx = torch::nonzero(owned == node);
  std::vector<torch::indexing::TensorIndex> columns;
  for (const auto d : make_range(idx.size(1)))
    columns.emplace_back(idx.select(1, d).contiguous());
  return _index.emplace(node, std::move(columns)).first->second;
}
