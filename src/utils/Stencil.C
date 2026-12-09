/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "Stencil.h"
#include "MooseError.h"
#include "libmesh/int_range.h"

#include <algorithm>
#include <cstdlib>
#include <map>

void
Stencil::add(std::vector<int> offset, Real coefficient, torch::Tensor field)
{
  if (offset.size() != _dim)
    mooseError(
        "Stencil entry has ", offset.size(), " offset components, the stencil is ", _dim, "D.");
  _entries.push_back({std::move(offset), coefficient, std::move(field)});
}

Stencil &
Stencil::operator+=(const Stencil & other)
{
  if (other.empty())
    return *this;
  if (empty() && _dim == 0)
    _dim = other._dim;
  if (other._dim != _dim)
    mooseError("Cannot add a ", other._dim, "D stencil to a ", _dim, "D stencil.");
  _entries.insert(_entries.end(), other._entries.begin(), other._entries.end());
  return *this;
}

bool
Stencil::operator==(const Stencil & other) const
{
  if (_dim != other._dim || size() != other.size())
    return false;
  for (const auto i : index_range(_entries))
  {
    const auto & a = _entries[i];
    const auto & b = other._entries[i];
    if (a.offset != b.offset || a.coefficient != b.coefficient ||
        a.field.defined() != b.field.defined())
      return false;
    if (a.field.defined() && !torch::equal(a.field, b.field))
      return false;
  }
  return true;
}

unsigned int
Stencil::radius() const
{
  unsigned int r = 0;
  for (const auto & entry : _entries)
    for (const auto o : entry.offset)
      r = std::max(r, unsigned(std::abs(o)));
  return r;
}

bool
Stencil::isBox() const
{
  for (const auto & entry : _entries)
    if (std::count_if(entry.offset.begin(), entry.offset.end(), [](int o) { return o != 0; }) > 1)
      return true;
  return false;
}

bool
Stencil::hasFields() const
{
  return std::any_of(
      _entries.begin(), _entries.end(), [](const auto & entry) { return entry.field.defined(); });
}

std::vector<std::vector<int>>
Stencil::offsets() const
{
  std::vector<std::vector<int>> result;
  result.reserve(_entries.size());
  for (const auto & entry : _entries)
    result.push_back(entry.offset);
  return result;
}

Stencil
Stencil::scaled(Real factor) const
{
  Stencil result(*this);
  for (auto & entry : result._entries)
    entry.coefficient *= factor;
  return result;
}

Stencil
Stencil::withoutFields() const
{
  Stencil result(*this);
  for (auto & entry : result._entries)
    entry.field = torch::Tensor();
  return result;
}

Stencil
Stencil::withField(const torch::Tensor & field) const
{
  Stencil result(*this);
  for (auto & entry : result._entries)
    entry.field = field;
  return result;
}

Stencil
Stencil::compose(const Stencil & other) const
{
  if (hasFields() || other.hasFields())
    mooseError("Stencil::compose supports constant coefficients only.");
  if (_dim != other._dim)
    mooseError("Cannot compose a ", _dim, "D stencil with a ", other._dim, "D stencil.");

  std::map<std::vector<int>, Real> composed;
  for (const auto & a : _entries)
    for (const auto & b : other._entries)
    {
      std::vector<int> offset(_dim);
      for (const auto d : make_range(_dim))
        offset[d] = a.offset[d] + b.offset[d];
      composed[offset] += a.coefficient * b.coefficient;
    }

  Stencil result(_dim);
  for (const auto & [offset, coefficient] : composed)
    result.add(offset, coefficient);
  return result;
}

torch::Tensor
Stencil::denseKernelWeights(const torch::TensorOptions & options) const
{
  if (hasFields())
    mooseError("Stencil::denseKernelWeights supports constant coefficients only.");

  // assembled in double precision on the host, in entry order, then converted once
  const int64_t r = radius();
  const int64_t ksize = 2 * r + 1;
  std::vector<int64_t> shape(_dim, ksize);
  auto kernel = torch::zeros(shape, torch::TensorOptions().dtype(torch::kFloat64));
  auto * data = kernel.data_ptr<double>();
  for (const auto & entry : _entries)
  {
    int64_t index = 0;
    for (const auto d : make_range(_dim))
      index = index * ksize + entry.offset[d] + r;
    data[index] += entry.coefficient;
  }
  return kernel.to(options);
}

Stencil
Stencil::pointStencil(unsigned int dim, Real c)
{
  Stencil result(dim);
  result.add(std::vector<int>(dim, 0), c);
  return result;
}

Stencil
Stencil::centralGradientStencil(unsigned int dim, unsigned int axis, unsigned int width, Real dx)
{
  if (width != 3 && width != 5)
    mooseError("Stencil::centralGradientStencil supports widths 3 and 5, not ", width, ".");
  if (axis >= dim)
    mooseError("Stencil::centralGradientStencil: axis ", axis, " of a ", dim, "D stencil.");

  // (offset, coefficient) at unit spacing
  static const std::vector<std::pair<int, double>> three{{1, 0.5}, {-1, -0.5}};
  static const std::vector<std::pair<int, double>> five{
      {1, 2.0 / 3.0}, {-1, -2.0 / 3.0}, {2, -1.0 / 12.0}, {-2, 1.0 / 12.0}};

  Stencil result(dim);
  for (const auto & [o, c] : width == 5 ? five : three)
  {
    std::vector<int> offset(dim, 0);
    offset[axis] = o;
    result.add(offset, static_cast<Real>(c / dx));
  }
  return result;
}

Stencil
Stencil::centralLaplacianStencil(unsigned int dim,
                                 unsigned int width,
                                 const std::vector<Real> & dx,
                                 Real factor)
{
  if (width != 3 && width != 5)
    mooseError("Stencil::centralLaplacianStencil supports widths 3 and 5, not ", width, ".");
  if (dx.size() < dim)
    mooseError("Stencil::centralLaplacianStencil needs a grid spacing per axis.");

  // per axis: (offset, coefficient) at unit spacing
  static const std::vector<std::pair<int, double>> three{{0, -2.0}, {1, 1.0}, {-1, 1.0}};
  static const std::vector<std::pair<int, double>> five{
      {0, -2.5}, {1, 4.0 / 3.0}, {-1, 4.0 / 3.0}, {2, -1.0 / 12.0}, {-2, -1.0 / 12.0}};
  const auto & weights = width == 5 ? five : three;

  Stencil result(dim);
  for (const auto axis : make_range(dim))
    for (const auto & [o, c] : weights)
    {
      std::vector<int> offset(dim, 0);
      offset[axis] = o;
      result.add(offset, static_cast<Real>(c / (dx[axis] * dx[axis]) * factor));
    }
  return result;
}
