/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "Stencil.h"

#include <torch/torch.h>
#include <vector>

/**
 * Applies one or more stencils (output channels) matrix-free to a tensor with ghost layers:
 *
 *   out[x, c] = sum_e coefficient_{c,e} * field_{c,e}(x) * in[x + offset_{c,e}]
 *
 * for every owned cell x. The input's leading dim() axes are spatial and carry `halo` valid
 * ghost layers on each side (halo >= radius); the caller fills them (halo exchange, boundary
 * conditions, or local padding). Any further input axes must have size 1 (2D LBM buffers).
 * The output covers the owned cells only, [owned...] for one channel and [owned..., C] for C
 * channels; a strided view (e.g. a buffer's owned block) is fine.
 *
 * The weights are built once, on the device of the options given (an input of another dtype
 * or device is computed in its own precision, with the weights cast once and cached; the
 * result is written into out with copy semantics). CONVOLUTION assembles a
 * dense (2r+1)^dim kernel and runs one at::convolution for all channels; SHIFTED_SUM adds
 * shifted views of the input, which skips the zero kernel entries and supports per-cell
 * fields. Both work in any dimension.
 */
class StencilKernel
{
public:
  enum class Method
  {
    CONVOLUTION,
    SHIFTED_SUM
  };

  StencilKernel() = default;
  /// one output channel per stencil (all of the same dimension)
  StencilKernel(const std::vector<Stencil> & channels,
                Method method,
                const torch::TensorOptions & options);
  StencilKernel(const Stencil & stencil, Method method, const torch::TensorOptions & options)
    : StencilKernel(std::vector<Stencil>{stencil}, method, options)
  {
  }

  bool defined() const { return _dim > 0; }
  unsigned int dim() const { return _dim; }
  unsigned int radius() const { return _radius; }
  unsigned int channels() const { return _channels; }
  Method method() const { return _method; }

  /// write the result into out (owned cells, trailing channel axis if channels() > 1)
  void apply(const torch::Tensor & in, int64_t halo, torch::Tensor out) const;
  /// the result as a new tensor
  torch::Tensor apply(const torch::Tensor & in, int64_t halo) const;

private:
  /// the spatial axes of in (trailing unit axes dropped), without the ghost layers beyond the
  /// stencil radius
  torch::Tensor cropped(const torch::Tensor & in, int64_t halo) const;
  void checkInput(const torch::Tensor & in, int64_t halo) const;

  unsigned int _dim = 0;
  unsigned int _radius = 0;
  unsigned int _channels = 0;
  Method _method = Method::CONVOLUTION;

  /// CONVOLUTION: [channels, 1, (2r+1)^dim]
  torch::Tensor _weight;
  /// _weight cast to the dtype/device of the last input that differed from it
  mutable torch::Tensor _weight_cast;
  /// the weights for an input: _weight, or a cached cast when the input's dtype/device differ
  const torch::Tensor & weightFor(const torch::Tensor & in) const;

  /// SHIFTED_SUM, per channel: constant entries merged by offset (first-seen order), then
  /// one term per field entry
  struct Term
  {
    std::vector<int> offset;
    Real coefficient;
    /// per-cell field on the owned block (undefined for a constant coefficient)
    torch::Tensor field;
  };
  std::vector<std::vector<Term>> _terms;
  /// contiguous accumulator of one channel (multi-channel SHIFTED_SUM)
  mutable torch::Tensor _scratch;

  /// out = sum of the channel's terms over in (owned cells)
  void accumulate(const std::vector<Term> & terms,
                  const torch::Tensor & source,
                  torch::Tensor out) const;
};

/**
 * The view of t with `halo` cells trimmed from both sides of each of the leading `dim` axes,
 * shifted by offset (|offset| <= halo per axis): t[x + offset] for every owned cell x.
 */
torch::Tensor
shiftedInterior(const torch::Tensor & t, int64_t halo, const std::vector<int> & offset);

/// shiftedInterior with the same halo on dim axes and a shift along one axis only
torch::Tensor shiftedInterior(
    const torch::Tensor & t, unsigned int dim, int64_t halo, unsigned int axis, int64_t shift);
