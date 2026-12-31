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
 * One term of a stencil (a linear operator), coefficient * field(x) * u(x + offset), added to (L
 * u)(x), where u is the variable the operator L acts on.
 */
struct StencilEntry
{
  /// offset or neighbor in cells along x, y, z, e.g. {1, 0}, {1, 1} or {-1, 0, 1}
  std::vector<int> offset;
  /// constant weight, including the grid spacing (e.g. 1/dx^2) and constant prefactors
  Real coefficient;
  /// physical field, e.g. diffusivity or mobility, on this rank's owned cells, taken at the
  /// output cell x; undefined if the term has no field
  torch::Tensor field;
};

/**
 * A linear operator L as a weighted sum over neighboring grid points of the variable u,
 * (L u)(x) = sum_e coefficient_e * field_e(x) * u(x + offset_e).
 *
 * A Stencil is plain data. StencilKernel applies it matrix-free to a tensor, and the implicit
 * solver assembles it into matrices (PetscFD). Entries keep the order they were added in, and
 * assembly sums them in that order, so the order is part of a stencil's floating-point
 * identity. Entries with the same offset are not merged (compose() merges them).
 */
class Stencil
{
public:
  using const_iterator = std::vector<StencilEntry>::const_iterator;

  Stencil() = default;
  explicit Stencil(unsigned int dim) : _dim(dim) {}

  /// spatial dimension (the length of every offset)
  unsigned int dim() const { return _dim; }

  /// append an entry
  void add(std::vector<int> offset, Real coefficient, torch::Tensor field = {});
  /// append every entry of other (same dimension); the sum of the two operators
  Stencil & operator+=(const Stencil & other);

  std::size_t size() const { return _entries.size(); }
  bool empty() const { return _entries.empty(); }
  const_iterator begin() const { return _entries.begin(); }
  const_iterator end() const { return _entries.end(); }
  const StencilEntry & operator[](std::size_t i) const { return _entries[i]; }

  /// same entries in the same order, with equal fields
  bool operator==(const Stencil & other) const;
  bool operator!=(const Stencil & other) const { return !(*this == other); }

  /// max |offset| over all entries and axes (0 for a point stencil)
  unsigned int radius() const;
  /// true if an entry has more than one nonzero offset component (needs a box stencil)
  bool isBox() const;
  /// true if any entry carries a per-cell field
  bool hasFields() const;
  /// the offsets of all entries, in order
  std::vector<std::vector<int>> offsets() const;

  /// copy with every coefficient multiplied by factor
  Stencil scaled(Real factor) const;
  /// copy with the per-cell fields dropped (same offsets and coefficients)
  Stencil withoutFields() const;
  /// copy with the same per-cell field on every entry
  Stencil withField(const torch::Tensor & field) const;
  /// the composition this(other(u)), one entry per offset in lexicographic order; constant
  /// coefficients only
  Stencil compose(const Stencil & other) const;

  /**
   * The coefficients as a dense (2r+1)^dim weight tensor, offset o at index o + r, for a
   * cross-correlation (torch convolution). Entries on the same offset are summed in order.
   * Constant coefficients only.
   */
  torch::Tensor denseKernelWeights(const torch::TensorOptions & options) const;

  /// builds the stencil with the single center entry c (e.g. a time derivative term)
  static Stencil pointStencil(unsigned int dim, Real c);

  /**
   * Builds the stencil of factor * (central-difference Laplacian), 3-point (width 3, second
   * order) or 5-point (width 5, fourth order) per axis, at grid spacing dx (one entry per axis).
   * It does not apply it. Per axis the entries are added in the order 0, +1, -1 (, +2, -2).
   */
  static Stencil centralLaplacianStencil(unsigned int dim,
                                         unsigned int width,
                                         const std::vector<Real> & dx,
                                         Real factor);

  /**
   * Builds the stencil of the central-difference first derivative along axis, 3-point (width 3,
   * second order) or 5-point (width 5, fourth order), at grid spacing dx. It does not apply it.
   */
  static Stencil
  centralGradientStencil(unsigned int dim, unsigned int axis, unsigned int width, Real dx);

private:
  unsigned int _dim = 0;
  std::vector<StencilEntry> _entries;
};
