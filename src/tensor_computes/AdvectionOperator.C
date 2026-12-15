/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "AdvectionOperator.h"
#include "DomainAction.h"
#include "TensorBC.h"

registerMooseObject("MarlinApp", UpwindAdvection);

InputParameters
UpwindAdvection::validParams()
{
  InputParameters params = TensorOperator<torch::Tensor>::validParams();
  params.addRequiredParam<TensorInputBufferName>("input", "The advected field T");
  params.addRequiredParam<TensorInputBufferName>(
      "velocity", "The cell-centered velocity u, a buffer with value_dimensions = dim");
  params.addParam<Real>("factor", 1, "Pre-factor for -div(u T)");
  params.addParam<MultiMooseEnum>(
      "open_boundaries",
      MultiMooseEnum(domain_face_names),
      "Non-periodic domain faces where the flow enters or leaves the domain. The other "
      "non-periodic faces are walls with no flux.");
  MooseEnum limiter("none minmod van_leer mc", "none");
  params.addParam<MooseEnum>(
      "limiter",
      limiter,
      "Slope limiter of the upwind face value: none (first order), or minmod, van_leer or mc "
      "(monotonized central) for a limited second-order value, from the most to the least "
      "diffusive. With a limiter the scheme is total variation diminishing for a Courant number "
      "|u| dt / dx up to 1 along one axis; keep sum_d |u_d| dt / dx_d below 1/2 for a flow at "
      "an angle.");
  params.addClassDescription("Computes -div(u T) with upwind face fluxes, first order or with a "
                             "limited second-order face value, as an explicit term (e.g. the "
                             "source of an implicit solve).");
  return params;
}

UpwindAdvection::UpwindAdvection(const InputParameters & parameters)
  : TensorOperator<torch::Tensor>(parameters),
    _input_name(getParam<TensorInputBufferName>("input")),
    _u_in(getInputBufferByName(_input_name, 1)),
    _velocity_name(getParam<TensorInputBufferName>("velocity")),
    // the velocity's halo is exchanged by computeBuffer, not filled from boundary conditions
    _velocity(getInputBufferByName(_velocity_name, 0)),
    _factor(getParam<Real>("factor")),
    _limiter(getParam<MooseEnum>("limiter").getEnum<Limiter>()),
    _closed(_dim)
{
  if (!_domain.isRealSpaceMode())
    mooseError("UpwindAdvection requires parallel_mode = REAL_SPACE.");

  const auto & periodic = _domain.getPeriodicDirections();
  for (const auto & item : getParam<MultiMooseEnum>("open_boundaries"))
  {
    const auto face = DomainFace(item.id());
    const auto axis = faceAxis(face);
    if (axis >= _dim)
      paramError("open_boundaries",
                 "The ",
                 TensorBC::faceName(face),
                 " face is not a face of this ",
                 _dim,
                 "D domain.");
    if (periodic[axis])
      paramError("open_boundaries",
                 "The ",
                 TensorBC::faceName(face),
                 " face is periodic; list only non-periodic faces as open.");
    _open[static_cast<unsigned int>(face)] = true;
  }

  // the slope buffers, read with no ghost layers (computeBuffer exchanges their halo, which needs
  // no boundary condition)
  if (_limiter != Limiter::NONE)
    for (const auto d : make_range(_dim))
    {
      _slope_names.push_back(name() + "_slope_" + "xyz"[d]);
      _slopes.push_back(&_tensor_problem.getBuffer<torch::Tensor>(_slope_names.back()));
    }
}

void
UpwindAdvection::check()
{
  // inflow takes T's face value from its boundary condition (on a lattice Boltzmann grid a face
  // without one leaves T's ghost cells unfilled)
  for (const auto face : make_range(6u))
    if (_open[face] && !_tensor_problem.getBoundaryCondition(_input_name, face))
      paramError("open_boundaries",
                 "The open ",
                 TensorBC::faceName(DomainFace(face)),
                 " face needs a boundary condition on '",
                 _input_name,
                 "' (e.g. a TensorDirichletBC with the inflow value) under [TensorComputes/BCs].");
}

torch::Tensor
UpwindAdvection::faceBlock(const torch::Tensor & t, unsigned int axis, int64_t shift) const
{
  const auto halo = int64_t(_tensor_problem.getMaxGhostLayer());
  const auto & owned = _domain.getLocalGridSize();
  auto b = t;
  for (const auto d : make_range(_dim))
    b = d == axis ? b.narrow(d, halo - 1 + shift, owned[d] + 1) : b.narrow(d, halo, owned[d]);
  return b;
}

void
UpwindAdvection::buildClosedFaces()
{
  // the media is final once the initial conditions ran, and the problem has exchanged its halo
  // then (beyond a domain face it holds the boundary cell's own value, where the walls and open
  // faces set the flux)
  const auto & solid_mask = _tensor_problem.solidMask();

  const auto & periodic = _domain.getPeriodicDirections();
  const auto & owned = _domain.getLocalGridSize();
  for (const auto d : make_range(_dim))
  {
    torch::Tensor closed;
    if (solid_mask.active())
    {
      const auto & media = solid_mask.media();
      closed = (faceBlock(media, d, 0) == 0) | (faceBlock(media, d, 1) == 0);
    }
    for (const bool upper : {false, true})
    {
      const auto face = domainFace(d, upper);
      if (periodic[d] || !_domain.ownsFace(face) || _open[static_cast<unsigned int>(face)])
        continue;
      if (!closed.defined())
        closed = torch::zeros_like(faceBlock(_u_in, d, 0), torch::kBool);
      closed.narrow(d, upper ? owned[d] : 0, 1).fill_(true);
    }
    _closed[d] = closed;
  }
}

torch::Tensor
UpwindAdvection::limitedSlope(const torch::Tensor & a, const torch::Tensor & b) const
{
  // zero where a and b differ in sign or one of them is zero (an extremum)
  const auto monotone = a * b > 0;
  torch::Tensor s;
  switch (_limiter)
  {
    case Limiter::MINMOD:
      s = torch::sign(a) * torch::minimum(a.abs(), b.abs());
      break;
    case Limiter::VAN_LEER:
      s = 2 * a * b / torch::where(monotone, a + b, torch::ones_like(a));
      break;
    case Limiter::MC:
      s = torch::sign(a) *
          torch::minimum(2 * torch::minimum(a.abs(), b.abs()), 0.5 * (a + b).abs());
      break;
    case Limiter::NONE:
      mooseError("Internal error: no limiter.");
  }
  return torch::where(monotone, s, torch::zeros_like(s));
}

void
UpwindAdvection::computeBuffer()
{
  if (_velocity.dim() != int64_t(_dim) + 1 || _velocity.size(-1) < int64_t(_dim))
    paramError("velocity",
               "The velocity '",
               _velocity_name,
               "' needs a trailing component axis with at least ",
               _dim,
               " entries (value_dimensions = dim).");

  // the velocity's halo, as face data: a face on a domain boundary then averages the boundary
  // cell's velocity with itself
  _tensor_problem.exchangeGhostLayers(_velocity_name, 1, int(_dim));
  if (!_closed_built)
  {
    buildClosedFaces();
    _closed_built = true;
  }

  const auto & periodic = _domain.getPeriodicDirections();
  const auto & owned = _domain.getLocalGridSize();
  const auto & grid_spacing = _domain.getGridSpacing();

  // the owned cells' limited slopes from the differences across their faces, then their halo
  // (as face data: beyond a domain face the boundary cell's slope, which no face value uses)
  if (_limiter != Limiter::NONE)
    for (const auto d : make_range(_dim))
    {
      auto D = faceBlock(_u_in, d, 1) - faceBlock(_u_in, d, 0);
      if (_closed[d].defined())
        D.masked_fill_(_closed[d], 0.0);
      ownedBlock(*_slopes[d])
          .copy_(limitedSlope(D.narrow(d, 0, owned[d]), D.narrow(d, 1, owned[d])));
      _tensor_problem.exchangeGhostLayers(_slope_names[d], 1, int(_dim));
    }

  auto result = torch::zeros_like(ownedBlock(_u_in));
  for (const auto d : make_range(_dim))
  {
    const auto u_f = 0.5 * (faceBlock(_velocity, d, 0).select(_dim, d) +
                            faceBlock(_velocity, d, 1).select(_dim, d));
    const auto T_lower = faceBlock(_u_in, d, 0);
    const auto T_upper = faceBlock(_u_in, d, 1);
    // the face value from the lower and from the upper cell, with a limiter extrapolated by
    // (1 - |C|) s / 2, the Lax-Wendroff time correction of the step's Courant number C
    torch::Tensor T_f;
    if (_limiter == Limiter::NONE)
      T_f = torch::where(u_f > 0, T_lower, T_upper);
    else
    {
      const auto weight =
          0.5 * (1.0 - (u_f.abs() * (_tensor_problem.subDt() / grid_spacing(d)))).clamp_min(0.0);
      T_f = torch::where(u_f > 0,
                         T_lower + weight * faceBlock(*_slopes[d], d, 0),
                         T_upper - weight * faceBlock(*_slopes[d], d, 1));
    }

    // an open domain face: inflow carries the face value of T's boundary condition (the mean of
    // the ghost and the boundary cell: c on a Dirichlet face), outflow the cell's face value
    for (const bool upper : {false, true})
    {
      const auto face = domainFace(d, upper);
      if (periodic[d] || !_domain.ownsFace(face) || !_open[static_cast<unsigned int>(face)])
        continue;
      const auto i = upper ? owned[d] : 0;
      const auto u = u_f.narrow(d, i, 1);
      const auto face_value = 0.5 * (T_lower.narrow(d, i, 1) + T_upper.narrow(d, i, 1));
      T_f.narrow(d, i, 1).copy_(
          torch::where(upper ? u < 0 : u > 0, face_value, T_f.narrow(d, i, 1)));
    }

    auto F = u_f * T_f;
    if (_closed[d].defined())
      F.masked_fill_(_closed[d], 0.0);
    result -= (F.narrow(d, 1, owned[d]) - F.narrow(d, 0, owned[d])) / grid_spacing(d);
  }
  ownedBlock(_u).copy_(_factor * result);
}
