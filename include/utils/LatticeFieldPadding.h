/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "GridHelpers.h"

class DomainAction;

/**
 * A scalar field of a lattice Boltzmann grid with one valid ghost layer on every side, for the
 * isotropic stencils. The walls of a lattice Boltzmann grid are bounce-back populations, not
 * ghost-cell boundary conditions. The halo holds the exchanged periodic neighbors; on the faces
 * listed as walls (this rank owns) the ghosts repeat the edge cells (zero normal gradient).
 */
class LatticeFieldPadding
{
public:
  /// halo: the field's ghost layers (one); zero_gradient_faces: the wall faces
  LatticeFieldPadding(const DomainAction & domain,
                      int64_t halo,
                      const std::vector<DomainFace> & zero_gradient_faces);

  /// the input field (owned + halo, with the trailing unit axis of 2D buffers) with one ghost
  /// layer on every side, [owned + 2, ...] without the unit axis
  torch::Tensor pad(const torch::Tensor & field) const;

  /// the padding of the stencils, one layer
  static constexpr int64_t width = 1;

private:
  const DomainAction & _domain;
  const unsigned int _dim;
  const int64_t _halo;
  /// per DomainFace: repeat the edge cell instead of the periodic neighbor
  std::array<bool, 6> _zero_gradient = {};
};
