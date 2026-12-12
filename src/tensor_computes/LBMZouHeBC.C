/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMZouHeBC.h"
#include "LatticeBoltzmannProblem.h"
#include "Lattice.h"

registerMooseObject("MarlinApp", LBMZouHeDensityBC);
registerMooseObject("MarlinApp", LBMZouHeVelocityBC);

template <LBMZouHeBCKind kind>
InputParameters
LBMZouHeBCTempl<kind>::validParams()
{
  InputParameters params = PopulationBC::validParams();
  params.addRequiredParam<TensorInputBufferName>("f", "Input buffer distribution function");
  switch (kind)
  {
    case LBMZouHeBCKind::DENSITY:
      params.addClassDescription("Zou-He boundary condition with a prescribed density.");
      params.addRequiredParam<std::string>("value", "Fixed input density");
      break;
    case LBMZouHeBCKind::VELOCITY:
      params.addClassDescription(
          "Zou-He boundary condition with a prescribed velocity normal to the face.");
      params.addRequiredParam<std::string>("value", "Fixed input velocity");
      params.addParam<bool>(
          "perturb",
          false,
          "Perturb the inlet velocity on the left face (D2Q9) by 1e-6 value sin(2 pi y / ny)");
      break;
  }
  return params;
}

template <LBMZouHeBCKind kind>
LBMZouHeBCTempl<kind>::LBMZouHeBCTempl(const InputParameters & parameters)
  : PopulationBC(parameters),
    _f(getInputBufferByName(getParam<TensorInputBufferName>("f"))),
    _value(_lb_problem.getConstant<Real>(getParam<std::string>("value"))),
    _perturb(kind == LBMZouHeBCKind::VELOCITY && getParam<bool>("perturb"))
{
  const auto & h = _lattice.host();
  const std::array<const std::vector<int64_t> *, 3> e = {&h.ex, &h.ey, &h.ez};
  const auto long_options = MooseTensor::intTensorOptions().dtype(torch::kLong);

  for (const auto f : make_range(6u))
  {
    const auto face = static_cast<DomainFace>(f);
    const auto d = faceAxis(face);
    if (d >= _dim)
      continue;

    // the directions with no component along the face's axis
    std::vector<int64_t> neutral;
    for (const auto i : make_range(int64_t(_lattice._q)))
      if ((*e[d])[i] == 0)
        neutral.push_back(i);
    _neutral[f] = torch::tensor(neutral, long_options);

    // the incoming directions in the order of the lattice's lower-face table (an upper face's
    // are their opposites, as in Lattice::incoming), and their opposites, the outgoing ones
    _outgoing[f] = _lattice.incoming(face).opposite;
    const auto & lower = d == 0 ? h.left : (d == 1 ? h.bottom : h.front);
    for (const auto l : lower)
    {
      const auto i = isUpperFace(face) ? h.op[l] : l;
      _incoming_host[f].push_back(i);
      _incoming_opposite_host[f].push_back(h.op[i]);
      // 2 w_i / cs2 e_i along the face's axis
      _incoming_factor[f].push_back(2.0 * h.weights[i] / _lattice.cs2() * (*e[d])[i]);
    }
  }
}

template <LBMZouHeBCKind kind>
void
LBMZouHeBCTempl<kind>::apply(DomainFace face)
{
  if (faceAxis(face) >= _dim)
    mooseError("There is no ",
               MooseUtils::toLower(MooseEnum(domain_face_names).getNames()[unsigned(face)]),
               " boundary in ",
               _dim,
               " dimensions.");

  if (_lattice._q == 9)
    d2q9Face(face);
  else
    genericFace(face);
}

template <LBMZouHeBCKind kind>
void
LBMZouHeBCTempl<kind>::genericFace(DomainFace face)
{
  const auto f = static_cast<unsigned int>(face);
  const int64_t d = faceAxis(face);
  const bool upper = isUpperFace(face);
  const int64_t i = upper ? _shape[d] - 1 : 0;
  auto f_face = _f_owned.select(d, i);
  auto u_face = _u_owned.select(d, i);

  // with u the velocity along the face's axis: rho (1 - u) = sum_neutral f + 2 sum_outgoing f on a
  // lower face, rho (1 + u) on an upper one
  auto moment = f_face.index_select(-1, _neutral[f]).sum(-1) +
                2.0 * f_face.index_select(-1, _outgoing[f]).sum(-1);
  switch (kind)
  {
    case LBMZouHeBCKind::DENSITY:
      // moment becomes u
      if (upper)
        moment.div_(_value).sub_(1.0);
      else
        moment.div_(-_value).add_(1.0);
      break;
    case LBMZouHeBCKind::VELOCITY:
      // moment becomes rho
      moment.div_(upper ? 1.0 + _value : 1.0 - _value);
      break;
  }

  // f_i = f_opp(i) + 2 w_i / cs2 e_i rho u along the face's axis (value is the given one of them)
  for (const auto k : index_range(_incoming_host[f]))
    u_face.select(-1, _incoming_host[f][k])
        .copy_(f_face.select(-1, _incoming_opposite_host[f][k]))
        .add_(moment, _incoming_factor[f][k] * _value);
}

template <LBMZouHeBCKind kind>
const torch::Tensor &
LBMZouHeBCTempl<kind>::inletVelocity()
{
  if (_u_x_perturbed.numel() == 0)
  {
    auto rank = _domain.comm().rank();
    std::array<int64_t, 3> begin, end;
    _domain.getLocalBounds(rank, begin, end);
    auto n_global = _domain.getGridSize();

    _u_x_perturbed = torch::empty({end[1] - begin[1], 1}, MooseTensor::floatTensorOptions());

    if (_perturb)
    {
      Real deltaU = 1.0e-6 * _value;
      torch::Tensor y_coords =
          torch::arange(begin[1], end[1], MooseTensor::floatTensorOptions()).unsqueeze(1) /
          n_global[1];
      _u_x_perturbed = _value + deltaU * torch::sin(y_coords * 2.0 * M_PI);
    }
    else
      _u_x_perturbed.fill_(_value);
  }
  return _u_x_perturbed;
}

template <LBMZouHeBCKind kind>
void
LBMZouHeBCTempl<kind>::d2q9Face(DomainFace face)
{
  // the D2Q9 directions: 1 +x, 2 +y, 3 -x, 4 -y, 5 (+x+y), 6 (-x+y), 7 (-x-y), 8 (+x-y)
  const int64_t d = faceAxis(face);
  const bool upper = isUpperFace(face);
  const int64_t i = upper ? _shape[d] - 1 : 0;
  auto f_face = _f_owned.select(d, i);
  auto u_face = _u_owned.select(d, i);

  // the rest and tangential directions (t+, t-), and the three that leave through the face
  const bool x = d == 0;
  auto f0 = f_face.select(-1, 0);
  auto ft_pos = f_face.select(-1, x ? 2 : 1);
  auto ft_neg = f_face.select(-1, x ? 4 : 3);
  const std::array<int64_t, 3> out = x ? (upper ? std::array<int64_t, 3>{1, 5, 8}
                                                : std::array<int64_t, 3>{3, 6, 7})
                                       : (upper ? std::array<int64_t, 3>{2, 5, 6}
                                                : std::array<int64_t, 3>{4, 7, 8});
  auto known = torch::add(f_face.select(-1, out[0]), f_face.select(-1, out[1]))
                   .add_(f_face.select(-1, out[2]))
                   .mul_(2.0)
                   .add_(f0)
                   .add_(ft_pos)
                   .add_(ft_neg);

  // the lower-face incoming tables (left for x, bottom for y) and their opposites
  const auto & h = _lattice.host();
  const auto & lower_in = x ? h.left : h.bottom;
  const auto & e_t = x ? h.ey : h.ex;
  const int lower_0 = lower_in[0];
  const int opp_0 = h.op[lower_0];

  // the moment along the inward normal: the prescribed one, or the one that follows
  torch::Tensor un;
  if (kind == LBMZouHeBCKind::DENSITY)
  {
    // known becomes u_n
    if (upper)
      known.div_(_value).sub_(1.0);
    else
      known.div_(-_value).add_(1.0);

    if (!upper)
    {
      u_face.select(-1, lower_0).copy_(f_face.select(-1, opp_0)).add_(known, 2.0 / 3.0 * _value);
      for (unsigned int k = 1; k < lower_in.size(); k++)
      {
        const int in_k = lower_in[k];
        const int opp_k = h.op[in_k];
        const double et = e_t[in_k];
        auto update =
            f_face.select(-1, opp_k) - 0.5 * et * (ft_pos - ft_neg) + (1.0 / 6.0) * _value * known;
        u_face.select(-1, in_k).copy_(update);
      }
    }
    else
    {
      u_face.select(-1, opp_0).copy_(f_face.select(-1, lower_0)).add_(known, -2.0 / 3.0 * _value);
      for (unsigned int k = 1; k < lower_in.size(); k++)
      {
        const int in_k = lower_in[k];
        const int opp_k = h.op[in_k];
        const double et_opp = e_t[opp_k];
        auto update = f_face.select(-1, in_k) + 0.5 * et_opp * (ft_neg - ft_pos) -
                      (1.0 / 6.0) * _value * known;
        u_face.select(-1, opp_k).copy_(update);
      }
    }
    return;
  }

  // VELOCITY: known becomes the density
  if (face == DomainFace::LEFT)
  {
    // the (optionally perturbed) inlet profile along y
    const auto & u_x = inletVelocity();
    auto u_x_safe = u_x.dim() < f_face.dim() - 1 ? u_x.unsqueeze(-1) : u_x;
    known.div_(1.0 - u_x_safe);

    u_face.select(-1, lower_0).copy_(f_face.select(-1, opp_0)).addcmul_(known, u_x_safe, 2.0 / 3.0);
    for (unsigned int k = 1; k < lower_in.size(); k++)
    {
      const int in_k = lower_in[k];
      const int opp_k = h.op[in_k];
      const double et = e_t[in_k];
      auto update =
          f_face.select(-1, opp_k) - 0.5 * et * (ft_pos - ft_neg) + (1.0 / 6.0) * known * u_x_safe;
      u_face.select(-1, in_k).copy_(update);
    }
    return;
  }

  if (!upper)
  {
    known.div_(1.0 - _value);
    u_face.select(-1, lower_0).copy_(f_face.select(-1, opp_0)).add_(known, 2.0 / 3.0 * _value);
    for (unsigned int k = 1; k < lower_in.size(); k++)
    {
      const int in_k = lower_in[k];
      const int opp_k = h.op[in_k];
      const double et = e_t[in_k];
      auto update =
          f_face.select(-1, opp_k) - 0.5 * et * (ft_pos - ft_neg) + (1.0 / 6.0) * known * _value;
      u_face.select(-1, in_k).copy_(update);
    }
  }
  else
  {
    known.div_(1.0 + _value);
    u_face.select(-1, opp_0).copy_(f_face.select(-1, lower_0)).add_(known, -2.0 / 3.0 * _value);
    for (unsigned int k = 1; k < lower_in.size(); k++)
    {
      const int in_k = lower_in[k];
      const int opp_k = h.op[in_k];
      const double et_opp = e_t[opp_k];
      auto update = f_face.select(-1, in_k) + 0.5 * et_opp * (ft_neg - ft_pos) -
                    (1.0 / 6.0) * known * _value;
      u_face.select(-1, opp_k).copy_(update);
    }
  }
}

template <LBMZouHeBCKind kind>
void
LBMZouHeBCTempl<kind>::computeBuffer()
{
  // the stream replaces the storage of f each substep
  _u_owned = ownedView(_u);

  _f_owned = ownedView(_f);

  PopulationBC::computeBuffer();
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}

template class LBMZouHeBCTempl<LBMZouHeBCKind::DENSITY>;
template class LBMZouHeBCTempl<LBMZouHeBCKind::VELOCITY>;
