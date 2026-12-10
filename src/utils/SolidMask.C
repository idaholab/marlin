/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "SolidMask.h"
#include "MooseError.h"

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
