/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "Lattice.h"

#include "libmesh/int_range.h"

namespace
{
/// cs^2 of the isotropic stencils, exactly 1/3
constexpr Real stencil_cs2 = 1.0 / 3.0;

template <typename T>
std::vector<T>
toHost(const torch::Tensor & t)
{
  if (!t.defined())
    return {};

  const auto c = t.to(torch::kCPU).to(c10::CppTypeToScalarType<T>::value).contiguous();
  const auto * data = c.template data_ptr<T>();
  return std::vector<T>(data, data + c.numel());
}
}

InputParameters
Lattice::validParams()
{
  InputParameters params = MooseObject::validParams();
  params.addClassDescription("Lattice Boltzmann lattice (velocity set).");
  params.registerBase("Lattice");
  return params;
}

Lattice::Lattice(const InputParameters & parameters) : MooseObject(parameters) {}

const Lattice::HostTables &
Lattice::host() const
{
  if (!_host)
    _host = HostTables{toHost<int64_t>(_ex),
                       toHost<int64_t>(_ey),
                       toHost<int64_t>(_ez),
                       toHost<int64_t>(_op),
                       toHost<int64_t>(_left),
                       toHost<int64_t>(_right),
                       toHost<int64_t>(_bottom),
                       toHost<int64_t>(_top),
                       toHost<int64_t>(_front),
                       toHost<int64_t>(_back),
                       toHost<Real>(_weights)};
  return *_host;
}

const torch::Tensor &
Lattice::velocities() const
{
  if (!_velocities.defined())
  {
    std::vector<torch::Tensor> e = {_ex, _ey, _ez};
    e.resize(dim());
    _velocities = torch::stack(e, /*dim=*/1).to(MooseTensor::floatTensorOptions());
  }
  return _velocities;
}

const torch::Tensor &
Lattice::forceProjection() const
{
  if (!_force_projection.defined())
    _force_projection = (velocities().t() * (_weights.unsqueeze(0) / cs2())).contiguous();
  return _force_projection;
}

void
Lattice::equilibriumVelocityTerms(const torch::Tensor & velocity, torch::Tensor & out_flat) const
{
  const auto d = dim();
  const int64_t N = out_flat.size(0);
  const auto vel_flat = velocity.slice(-1, 0, d).reshape({N, d});

  const auto usqr = vel_flat.square().sum(-1, /*keepdim=*/true); // [N, 1]
  const auto edotu = torch::mm(vel_flat, velocities().t());      // [N, Q]

  torch::square_out(out_flat, edotu).div_(2.0 * cs4());
  out_flat.add_(edotu, /*alpha=*/1.0 / cs2());
  out_flat.sub_(usqr, /*alpha=*/1.0 / (2.0 * cs2()));
}

void
Lattice::equilibrium(const torch::Tensor & rho,
                     const torch::Tensor & velocity,
                     torch::Tensor & out) const
{
  const int64_t N = out.numel() / _q;
  auto out_flat = out.view({N, _q});

  equilibriumVelocityTerms(velocity, out_flat);
  out_flat.add_(1.0);
  out_flat.mul_(_weights.view({1, _q}));
  if (rho.defined())
    out_flat.mul_(rho.reshape({N, 1}));
}

torch::Tensor
Lattice::equilibrium(const torch::Tensor & rho, const torch::Tensor & velocity) const
{
  auto shape = velocity.sizes().vec();
  shape.back() = _q;
  auto out = torch::empty(shape, velocity.options());
  equilibrium(rho, velocity, out);
  return out;
}

void
Lattice::firstOrderEquilibrium(const torch::Tensor & phi,
                               const torch::Tensor & velocity,
                               torch::Tensor & out) const
{
  const auto d = dim();
  const int64_t N = out.numel() / _q;
  auto out_flat = out.view({N, _q});
  const auto vel_flat = velocity.slice(-1, 0, d).reshape({N, d});

  torch::mm_out(out_flat, vel_flat, velocities().t());
  out_flat.div_(cs2());
  out_flat.add_(1.0);
  out_flat.mul_(_weights.view({1, _q}));
  out_flat.mul_(phi.reshape({N, 1}));
}

Lattice::Incoming
Lattice::incoming(DomainFace face) const
{
  // the tables list the incoming directions of the lower faces; an upper face's incoming
  // directions are their opposites
  const torch::Tensor * lower = nullptr;
  switch (faceAxis(face))
  {
    case 0:
      lower = &_left;
      break;
    case 1:
      lower = &_bottom;
      break;
    default:
      lower = &_front;
  }

  if (!lower->defined() || lower->numel() == 0)
  {
    const auto none = torch::empty({0}, MooseTensor::intTensorOptions().dtype(torch::kLong));
    return {none, none};
  }

  const auto in = lower->to(torch::kLong);
  const auto out = _op.index_select(0, in).to(torch::kLong);
  return isUpperFace(face) ? Incoming{out, in} : Incoming{in, out};
}

Stencil
Lattice::isotropicGradientStencil(unsigned int dim, unsigned int axis) const
{
  const auto & h = host();
  return isotropicGradientStencil({h.ex, h.ey, h.ez}, h.weights, dim, axis);
}

Stencil
Lattice::isotropicLaplacianStencil(unsigned int dim) const
{
  const auto & h = host();
  return isotropicLaplacianStencil({h.ex, h.ey, h.ez}, h.weights, dim);
}

Stencil
Lattice::isotropicGradientStencil(const std::array<std::vector<int64_t>, 3> & e,
                                  const std::vector<Real> & weights,
                                  unsigned int dim,
                                  unsigned int axis)
{
  if (axis >= dim)
    ::mooseError("Lattice::isotropicGradientStencil: axis ", axis, " on a ", dim, "D grid.");
  Stencil stencil(dim);
  for (const auto i : index_range(weights))
  {
    // a direction with a component on an axis beyond dim does not belong to this grid
    if (dim < 3 && e[2][i] != 0)
      continue;
    if (e[axis][i] == 0)
      continue;
    std::vector<int> offset(dim);
    for (const auto d : make_range(dim))
      offset[d] = int(e[d][i]);
    stencil.add(offset, weights[i] * Real(e[axis][i]) / stencil_cs2);
  }
  return stencil;
}

Stencil
Lattice::isotropicLaplacianStencil(const std::array<std::vector<int64_t>, 3> & e,
                                   const std::vector<Real> & weights,
                                   unsigned int dim)
{
  Stencil stencil(dim);
  Real center = 0.0;
  Real sum_w = 0.0;
  for (const auto i : index_range(weights))
  {
    if (dim < 3 && e[2][i] != 0)
      continue;
    sum_w += weights[i];
    bool is_center = true;
    std::vector<int> offset(dim);
    for (const auto d : make_range(dim))
    {
      offset[d] = int(e[d][i]);
      is_center = is_center && offset[d] == 0;
    }
    if (is_center)
      center += weights[i];
    else
      stencil.add(offset, 2.0 * weights[i] / stencil_cs2);
  }
  stencil.add(std::vector<int>(dim, 0), 2.0 * (center - sum_w) / stencil_cs2);
  return stencil;
}
