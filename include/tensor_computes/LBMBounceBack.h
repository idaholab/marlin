/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "PopulationBC.h"

/**
 * LBMBounceBack object
 */
class LBMBounceBack : public PopulationBC
{
public:
  static InputParameters validParams();

  LBMBounceBack(const InputParameters & parameters);

  void computeBuffer() override;

protected:
  void apply(DomainFace face) override;
  void applyWall() override;

  const std::vector<torch::Tensor> & _f_old;
  torch::Tensor _f_old_owned;

  // whether or not apply bounce back in the corners
  const bool _exclude_corners_x;
  const bool _exclude_corners_y;
  const bool _exclude_corners_z;

  /// the cells [start, end) along each axis that a face boundary bounces back
  std::array<int64_t, 3> _start, _end;

  /// the incoming directions at each face (by DomainFace), and their opposites
  std::array<torch::Tensor, 6> _face_dirs, _face_opposite;

  /// index columns (x, y, z, q) of the wall entries bounced back, built on the first step, and
  /// the entries they are read from (the direction replaced by its opposite)
  std::vector<torch::indexing::TensorIndex> _boundary_index, _opposite_index;
};
