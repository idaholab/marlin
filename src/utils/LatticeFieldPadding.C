/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LatticeFieldPadding.h"
#include "DomainAction.h"

#include "libmesh/int_range.h"

LatticeFieldPadding::LatticeFieldPadding(const DomainAction & domain,
                                         int64_t halo,
                                         const std::vector<DomainFace> & zero_gradient_faces)
  : _domain(domain), _dim(domain.getDim()), _halo(halo)
{
  if (_halo != width)
    mooseError("LatticeFieldPadding supports fields with a halo of one layer, not ", _halo, ".");
  for (const auto face : zero_gradient_faces)
  {
    if (faceAxis(face) >= _dim)
      mooseError("The zero gradient face is not a face of the ", _dim, "D domain.");
    _zero_gradient[static_cast<unsigned int>(face)] = true;
  }
}

torch::Tensor
LatticeFieldPadding::pad(const torch::Tensor & field) const
{
  namespace F = torch::nn::functional;

  // the halo holds the periodic neighbors (the exchange wrapped it)
  torch::Tensor padded = field;

  // the wall faces repeat the edge cells, on the ranks that own the face
  bool copied = false;
  for (const auto d : make_range(_dim))
    for (const bool upper : {false, true})
    {
      const auto face = domainFace(d, upper);
      if (!_zero_gradient[static_cast<unsigned int>(face)] || !_domain.ownsFace(face))
        continue;
      if (!copied)
      {
        // do not write into the shared buffer
        padded = padded.clone();
        copied = true;
      }
      const auto n = padded.size(d);
      padded.narrow(d, upper ? n - 1 : 0, 1).copy_(padded.narrow(d, upper ? n - 2 : 1, 1));
    }
  return padded;
}
