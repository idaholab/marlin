/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "StencilKernel.h"
#include "MooseError.h"
#include "libmesh/int_range.h"

#include <algorithm>
#include <map>

torch::Tensor
shiftedInterior(const torch::Tensor & t, int64_t halo, const std::vector<int> & offset)
{
  auto view = t;
  for (const auto d : index_range(offset))
    view = view.narrow(d, halo + offset[d], t.size(d) - 2 * halo);
  return view;
}

torch::Tensor
shiftedInterior(
    const torch::Tensor & t, unsigned int dim, int64_t halo, unsigned int axis, int64_t shift)
{
  auto view = t;
  for (const auto d : make_range(dim))
    view = view.narrow(d, halo + (d == axis ? shift : 0), t.size(d) - 2 * halo);
  return view;
}

StencilKernel::StencilKernel(const std::vector<Stencil> & channels,
                             Method method,
                             const torch::TensorOptions & options)
  : _channels(channels.size()), _method(method)
{
  if (channels.empty())
    mooseError("StencilKernel needs at least one stencil.");
  _dim = channels[0].dim();
  if (_dim == 0)
    mooseError("StencilKernel needs a stencil of dimension 1, 2 or 3.");
  for (const auto & stencil : channels)
  {
    if (stencil.dim() != _dim)
      mooseError("The stencils of a StencilKernel must have the same dimension.");
    _radius = std::max(_radius, stencil.radius());
  }

  if (_method == Method::CONVOLUTION)
  {
    // one dense kernel per channel, all at the common radius: pad each to (2R+1)^dim
    const int64_t R = _radius;
    std::vector<torch::Tensor> kernels;
    for (const auto & stencil : channels)
    {
      if (stencil.hasFields())
        mooseError("StencilKernel: a stencil with per-cell fields needs SHIFTED_SUM.");
      auto k = stencil.denseKernelWeights(options);
      const int64_t pad = R - int64_t(stencil.radius());
      if (pad > 0)
        k = torch::constant_pad_nd(k, std::vector<int64_t>(2 * _dim, pad));
      kernels.push_back(k);
    }
    _weight = torch::stack(kernels).unsqueeze(1).contiguous();
    return;
  }

  // SHIFTED_SUM: per channel, the constant entries merged by offset in first-seen order (zero
  // sums dropped), then each field entry as its own term
  for (const auto & stencil : channels)
  {
    std::vector<std::vector<int>> order;
    std::map<std::vector<int>, double> merged;
    std::vector<Term> field_terms;
    for (const auto & entry : stencil)
      if (entry.field.defined())
        field_terms.push_back({entry.offset, entry.coefficient, entry.field.to(options)});
      else
      {
        auto [it, inserted] = merged.try_emplace(entry.offset, 0.0);
        if (inserted)
          order.push_back(entry.offset);
        it->second += entry.coefficient;
      }

    std::vector<Term> terms;
    for (const auto & offset : order)
      if (merged[offset] != 0.0)
        terms.push_back({offset, merged[offset], {}});
    terms.insert(terms.end(), field_terms.begin(), field_terms.end());
    if (terms.empty())
      terms.push_back({std::vector<int>(_dim, 0), 0.0, {}});
    _terms.push_back(std::move(terms));
  }
}

const torch::Tensor &
StencilKernel::weightFor(const torch::Tensor & in) const
{
  if (_weight.scalar_type() == in.scalar_type() && _weight.device() == in.device())
    return _weight;
  if (!_weight_cast.defined() || _weight_cast.scalar_type() != in.scalar_type() ||
      _weight_cast.device() != in.device())
    _weight_cast = _weight.to(in.options());
  return _weight_cast;
}

void
StencilKernel::checkInput(const torch::Tensor & in, int64_t halo) const
{
  if (!defined())
    mooseError("StencilKernel::apply on an undefined kernel.");
  if (in.dim() < int64_t(_dim))
    mooseError("StencilKernel: the input has ", in.dim(), " axes, the stencil is ", _dim, "D.");
  for (const auto d : make_range(int64_t(_dim), in.dim()))
    if (in.size(d) != 1)
      mooseError(
          "StencilKernel: the input's axes after the ", _dim, " spatial ones must have size 1.");
  if (halo < int64_t(_radius))
    mooseError("StencilKernel: the input has ",
               halo,
               " ghost layers, the stencil needs ",
               _radius,
               ". Use parallel_mode = REAL_SPACE so that the operator's ghost layers are "
               "allocated and filled.");
}

torch::Tensor
StencilKernel::cropped(const torch::Tensor & in, int64_t halo) const
{
  // the spatial axes only, without the ghost layers beyond the stencil radius
  auto view = in;
  while (view.dim() > int64_t(_dim))
    view = view.squeeze(-1);
  const int64_t extra = halo - int64_t(_radius);
  if (extra > 0)
    for (const auto d : make_range(_dim))
      view = view.narrow(d, extra, in.size(d) - 2 * extra);
  return view;
}

void
StencilKernel::accumulate(const std::vector<Term> & terms,
                          const torch::Tensor & source,
                          torch::Tensor out) const
{
  const int64_t r = _radius;
  bool first = true;
  for (const auto & term : terms)
  {
    const auto view = shiftedInterior(source, r, term.offset);
    if (term.field.defined())
    {
      const auto field = term.field.view(out.sizes());
      if (first)
        at::mul_out(out, view, field).mul_(term.coefficient);
      else
        out.add_(view * field, term.coefficient);
    }
    else if (first)
      at::mul_out(out, view, term.coefficient);
    else
      out.add_(view, term.coefficient);
    first = false;
  }
}

void
StencilKernel::apply(const torch::Tensor & in, int64_t halo, torch::Tensor out) const
{
  checkInput(in, halo);
  const auto source = cropped(in, halo);

  // the expected output: the owned cells, a trailing channel axis for several channels
  std::vector<int64_t> owned;
  for (const auto d : make_range(_dim))
    owned.push_back(source.size(d) - 2 * int64_t(_radius));
  auto shape = owned;
  if (_channels > 1)
    shape.push_back(_channels);
  if (out.sizes() != c10::IntArrayRef(shape))
    mooseError("StencilKernel: the output has shape ",
               out.sizes(),
               ", the owned cells need ",
               c10::IntArrayRef(shape),
               ".");

  if (_method == Method::CONVOLUTION)
  {
    std::vector<int64_t> input_view{1, 1};
    input_view.insert(input_view.end(), source.sizes().begin(), source.sizes().end());
    // conv1d/2d/3d by the kernel's dimension; no padding, the halo supplies the neighbors
    const auto result = at::convolution(source.reshape(input_view),
                                        weightFor(source),
                                        {},
                                        std::vector<int64_t>(_dim, 1),
                                        std::vector<int64_t>(_dim, 0),
                                        std::vector<int64_t>(_dim, 1),
                                        false,
                                        std::vector<int64_t>(_dim, 0),
                                        1)
                            .squeeze(0);
    // result: [C, owned...]
    if (_channels == 1)
      out.copy_(result.squeeze(0));
    else
      for (const auto c : make_range(_channels))
        out.select(-1, c).copy_(result.select(0, c));
    return;
  }

  // SHIFTED_SUM, accumulated in the input's precision: directly into out when they match
  const bool same_type =
      source.scalar_type() == out.scalar_type() && source.device() == out.device();
  if (_channels == 1 && same_type)
  {
    accumulate(_terms[0], source, out);
    return;
  }

  // per channel into a contiguous accumulator, then into the (strided) channel slot of out
  if (!_scratch.defined() || _scratch.sizes() != c10::IntArrayRef(owned) ||
      _scratch.scalar_type() != source.scalar_type() || _scratch.device() != source.device())
    _scratch = torch::empty(owned, source.options());
  for (const auto c : make_range(_channels))
  {
    accumulate(_terms[c], source, _scratch);
    (_channels == 1 ? out : out.select(-1, c)).copy_(_scratch);
  }
}

torch::Tensor
StencilKernel::apply(const torch::Tensor & in, int64_t halo) const
{
  checkInput(in, halo);
  std::vector<int64_t> shape;
  for (const auto d : make_range(_dim))
    shape.push_back(in.size(d) - 2 * halo);
  if (_channels > 1)
    shape.push_back(_channels);
  auto out = torch::empty(shape, in.options());
  apply(in, halo, out);
  return out;
}
