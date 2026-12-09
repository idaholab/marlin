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
  if (_halo != 0 && _halo != width)
    mooseError("LatticeFieldPadding supports fields with no halo or a halo of one layer, not ",
               _halo,
               ".");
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

  // 2D scalar buffers have a trailing unit axis (a view; the buffer is shared)
  const auto scalar = _dim == 2 && field.dim() > 2 ? field.squeeze(-1) : field;

  torch::Tensor padded;
  if (_halo == 0)
  {
    // serial: wrap every axis (pad takes the last axis first, and a batch and channel axis)
    std::vector<int64_t> pad(2 * _dim, width);
    padded = F::pad(scalar.unsqueeze(0).unsqueeze(0), F::PadFuncOptions(pad).mode(torch::kCircular))
                 .squeeze(0)
                 .squeeze(0);
  }
  else
    // parallel: the halo already holds the periodic neighbors
    padded = scalar;

  // the wall faces repeat the edge cells; in parallel only on the ranks that own the face
  bool copied = _halo == 0;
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
