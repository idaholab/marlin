/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GridHelpers.h"

#include "libmesh/int_range.h"

torch::Tensor
ownedView(const torch::Tensor & t, unsigned int dim, int64_t halo, unsigned int axis, int64_t shift)
{
  auto view = t;
  for (const auto d : make_range(dim))
    view = view.narrow(d, halo + (d == axis ? shift : 0), t.size(d) - 2 * halo);
  return view;
}

torch::Tensor
ownedView(const torch::Tensor & t, int64_t halo, const std::vector<int> & offset)
{
  auto view = t;
  for (const auto d : index_range(offset))
    view = view.narrow(d, halo + offset[d], t.size(d) - 2 * halo);
  return view;
}
