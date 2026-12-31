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

  /**
   * A copy of the media, with its ghost layers, where the wall layer (the fluid cells, media > 0,
   * next to a solid cell, media == 0) is marked -1. Built at the first call and kept for the run
   * (a later attach() does not rebuild it); the population BCs make that call once the initial
   * conditions have written the media. The neighbors come from the exchanged ghost layers; beyond a
   * non-periodic domain face this rank owns (owns_face, per DomainFace) no cell is solid.
   */
  const torch::Tensor & wallLayer(unsigned int dim,
                                  const std::array<bool, 3> & periodic,
                                  const std::array<bool, 6> & owns_face,
                                  unsigned int ghost) const;

  /// index columns (x, y[, z]) of the owned cells where the media (with the wall layer marked
  /// -1 for node == -1) equals node; cached per node
  const std::vector<torch::indexing::TensorIndex> & index(int node,
                                                          unsigned int dim,
                                                          const std::array<bool, 3> & periodic,
                                                          const std::array<bool, 6> & owns_face,
                                                          unsigned int ghost) const;

private:
  bool _active = false;
  torch::Tensor _media;
  torch::Tensor _media_owned;
  /// cached (media_owned == 0), the flat indices of its solid cells, and their index columns
  /// (only on a sparse media, see build())
  torch::Tensor _solid;
  torch::Tensor _solid_index;
  std::vector<torch::indexing::TensorIndex> _solid_columns;

  /// cached wallLayer() and index()
  mutable torch::Tensor _wall_layer;
  mutable std::map<int, std::vector<torch::indexing::TensorIndex>> _index;
};
