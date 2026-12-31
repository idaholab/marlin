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
  // the same cells as index columns (x, y[, z]), for views with a halo when solids are sparse
  // (index_put_ is faster than masked_fill_ there; on a dense media, e.g. 35% solid, it is not)
  _solid_columns.clear();
  if (_solid_index.numel() < 0.05 * _solid.numel())
  {
    const auto idx = torch::nonzero(_solid);
    for (const auto d : make_range(idx.size(1)))
      _solid_columns.emplace_back(idx.select(1, d).contiguous());
  }
}

void
SolidMask::fill(torch::Tensor & t, int node, Real value) const
{
  if (!_active)
    return;

  // the cached _solid/_solid_index are built for the solid marker 0 only; any other marker
  // (e.g. solid_values = '0 2' for one fluid of a multi-fluid media) needs its own mask
  const bool cached = node == 0 && _solid.defined();

  // fast paths over the owned nodes: fill only the solid cells, so the cost scales with the
  // number of solid nodes instead of every entry of t
  if (cached && _solid_index.defined() && t.dim() >= _solid.dim() &&
      t.sizes().slice(0, _solid.dim()) == _solid.sizes())
  {
    if (t.is_contiguous())
    {
      t.view({_solid.numel(), -1}).index_fill_(0, _solid_index, value);
      return;
    }
    // the owned view of a buffer with a halo, on a sparse media: index its solid cells
    if (!_solid_columns.empty())
    {
      t.index_put_(_solid_columns, torch::scalar_tensor(value, t.options()));
      return;
    }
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
                     const std::array<bool, 6> & owns_face,
                     unsigned int ghost) const
{
  if (_wall_layer.defined())
    return _wall_layer;
  if (!_active)
    mooseError("SolidMask::wallLayer: the problem has no media buffer.");

  _wall_layer = _media.clone();

  // [x, y, z] (a unit z axis in 2D)
  auto mesh = dim == 2 ? _wall_layer.unsqueeze(2) : _wall_layer;
  auto zeros_mask = (mesh == 0).to(MooseTensor::floatTensorOptions());

  // the neighbors come from the halo, which the exchange filled across the periodic faces and
  // from the neighboring ranks; beyond a non-periodic domain face no solid neighbors the domain
  auto owned = ::ownedView(mesh, dim, ghost);
  for (const auto d : make_range(dim))
    if (!periodic[d])
      for (const bool upper : {false, true})
        if (owns_face[2 * d + upper])
          zeros_mask.narrow(d, upper ? zeros_mask.size(d) - ghost : 0, ghost).zero_();
  zeros_mask = zeros_mask.unsqueeze(0).unsqueeze(0);

  torch::Tensor has_zero_neighbor;
  if (dim == 2)
    has_zero_neighbor = torch::max_pool3d(zeros_mask, {3, 3, 1}, {1, 1, 1}, {0, 0, 0});
  else if (dim == 3)
    has_zero_neighbor = torch::max_pool3d(zeros_mask, {3, 3, 3}, {1, 1, 1}, {0, 0, 0});
  else
    mooseError("Domain dimension not supported.");

  has_zero_neighbor = has_zero_neighbor.squeeze(0).squeeze(0);

  auto boundary_mask = (owned > 0) & (has_zero_neighbor > 0);
  owned.copy_(torch::where(boundary_mask, torch::full_like(owned, -1), owned));
  return _wall_layer;
}

const std::vector<torch::indexing::TensorIndex> &
SolidMask::index(int node,
                 unsigned int dim,
                 const std::array<bool, 3> & periodic,
                 const std::array<bool, 6> & owns_face,
                 unsigned int ghost) const
{
  if (const auto it = _index.find(node); it != _index.end())
    return it->second;

  // the wall layer is marked in a copy of the media; any other node is read from the media
  const auto & media = node == -1 ? wallLayer(dim, periodic, owns_face, ghost) : _media;
  auto owned = ::ownedView(dim == 2 ? media.unsqueeze(2) : media, dim, ghost);

  const auto idx = torch::nonzero(owned == node);
  std::vector<torch::indexing::TensorIndex> columns;
  for (const auto d : make_range(idx.size(1)))
    columns.emplace_back(idx.select(1, d).contiguous());
  return _index.emplace(node, std::move(columns)).first->second;
}
