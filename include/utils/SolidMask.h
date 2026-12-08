/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "MooseTypes.h"
#include <torch/torch.h>
#include <vector>

/**
 * The solid cells of an embedded domain, from an integer media buffer (0 = solid). It fills a
 * tensor over the owned cells with a value at the solid cells. Empty (every fill a no-op) if
 * the problem has no media buffer.
 */
class SolidMask
{
public:
  /// use media, the media buffer with its ghost layers, and its owned view
  void attach(const torch::Tensor & media, const torch::Tensor & media_owned);

  /// cache the solid cells of the owned media; call once the media is final (after the ICs)
  void build();

  /// true if the problem has a media buffer
  bool active() const { return _active; }

  /// the media buffer, with its ghost layers
  const torch::Tensor & media() const { return _media; }

  /// set t (over the owned cells, with an optional trailing axis) to value where media == node
  void fill(torch::Tensor & t, int node = 0, Real value = 0) const;

  /// set t to values[i] where media == nodes[i] (zeros if values is empty)
  void fill(torch::Tensor & t,
            const std::vector<int> & nodes,
            const std::vector<Real> & values = {}) const;

private:
  bool _active = false;
  torch::Tensor _media;
  torch::Tensor _media_owned;
  /// cached (media_owned == 0), and the flat indices of its solid cells
  torch::Tensor _solid;
  torch::Tensor _solid_index;
};
