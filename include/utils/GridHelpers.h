/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include <torch/torch.h>

#include <string>
#include <vector>

/// a face of the domain, numbered 2 axis + upper
enum class DomainFace : unsigned int
{
  LEFT = 0,   // -X
  RIGHT = 1,  // +X
  BOTTOM = 2, // -Y
  TOP = 3,    // +Y
  FRONT = 4,  // -Z
  BACK = 5    // +Z
};

/// the input-file names of the faces, in DomainFace order
inline const std::string domain_face_names = "left right bottom top front back";

/// the axis (0 = X, 1 = Y, 2 = Z) normal to face
inline unsigned int
faceAxis(DomainFace face)
{
  return static_cast<unsigned int>(face) / 2;
}

/// true for the upper (+) face of its axis
inline bool
isUpperFace(DomainFace face)
{
  return static_cast<unsigned int>(face) % 2 == 1;
}

/// the face of axis on the given side
inline DomainFace
domainFace(unsigned int axis, bool upper)
{
  return static_cast<DomainFace>(2 * axis + (upper ? 1 : 0));
}

/**
 * The owned block of t, a tensor with halo cells on both sides of each of its leading dim axes,
 * shifted by shift cells along axis: t[x + shift e_axis] for every owned cell x. The owned size
 * along each axis is t.size(d) - 2 halo. A view, no copy.
 */
torch::Tensor ownedView(const torch::Tensor & t,
                        unsigned int dim,
                        int64_t halo,
                        unsigned int axis = 0,
                        int64_t shift = 0);

/// the owned block of t shifted by offset (one entry per leading axis, |offset| <= halo)
torch::Tensor ownedView(const torch::Tensor & t, int64_t halo, const std::vector<int> & offset);
