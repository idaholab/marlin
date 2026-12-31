/**********************************************************************/
/*                    DO NOT MODIFY THIS HEADER                       */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */

/**********************************************************************/
#include "LBMCollisionDynamics.h"

using namespace torch::indexing;

registerMooseObject("MarlinApp", LBMBGKCollision);
registerMooseObject("MarlinApp", LBMMRTCollision);
registerMooseObject("MarlinApp", LBMSmagorinskyCollision);
registerMooseObject("MarlinApp", LBMSmagorinskyMRTCollision);

template <int coll_dyn>
InputParameters
LBMCollisionDynamicsTempl<coll_dyn>::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();

  const char * descriptions[] = {"BGK collision.",
                                 "MRT collision.",
                                 "BGK collision with a Smagorinsky eddy viscosity.",
                                 "MRT collision with a Smagorinsky eddy viscosity."};
  params.addClassDescription(descriptions[coll_dyn]);
  params.addRequiredParam<TensorInputBufferName>("f", "Input buffer distribution function");
  params.addRequiredParam<TensorInputBufferName>("feq",
                                                 "Input buffer equilibrium distribution function");
  params.addParam<TensorInputBufferName>(
      "local_relaxation_matrix", "S", "Locally computed diagonal relaxation matrix");
  params.addParam<TensorInputBufferName>("tau_tensor", "tau_tensor", "Relaxation tensor");
  params.addParam<std::string>("tau0", "1.0", "Relaxation parameter");
  params.addParam<std::string>("Cs", "0.1", "Smagorinsky constant");
  params.addParam<bool>(
      "projection", false, "Whether or not to project non-equilibrium onto Hermite space.");
  params.addParam<bool>(
      "is_dynamic_relaxation", false, "Whether or not to use dynamic relaxation.");
  return params;
}

template <int coll_dyn>
LBMCollisionDynamicsTempl<coll_dyn>::LBMCollisionDynamicsTempl(const InputParameters & parameters)
  : LatticeBoltzmannOperator(parameters),
    _f(getInputBuffer("f")),
    _feq(getInputBuffer("feq")),
    _input_relaxation_matrix(getInputBuffer("local_relaxation_matrix")),
    _tau_tensor(getInputBuffer("tau_tensor")),
    _tau_0(_tensor_problem.getConstant<Real>(getParam<std::string>("tau0"))),
    _C_s(_tensor_problem.getConstant<Real>(getParam<std::string>("Cs"))),
    _delta_x(1.0),
    _projection(getParam<bool>("projection")),
    _is_dynamic_relaxation(getParam<bool>("is_dynamic_relaxation"))
{
  // the scratch tensors have the buffers' layout (with the halo)
  const auto cells = _tensor_problem.getLocalTensorShape({});

  // plain BGK (no projection, constant tau) is a single lerp and needs no fneq buffer
  if (!(coll_dyn == 0 && !_projection && !_is_dynamic_relaxation))
    _fneq = torch::zeros(_tensor_problem.getLocalTensorShape({_lattice._q}),
                         MooseTensor::floatTensorOptions());

  int64_t N = 1;
  for (const auto n : cells)
    N *= n;

  // Hermite Pre-allocations
  if (_projection)
  {
    torch::Tensor e_xyz = torch::stack({_lattice._ex, _lattice._ey, _lattice._ez}, 0)
                              .to(MooseTensor::floatTensorOptions());
    _C_mat = (e_xyz.t().unsqueeze(2) * e_xyz.t().unsqueeze(1)).view({_lattice._q, 9});
    auto identity_flat = torch::eye(3, MooseTensor::floatTensorOptions()).flatten().unsqueeze(0);
    torch::Tensor H2 = _C_mat / _lattice.cs2() - identity_flat;
    _P_mat = ((1.0 / (2.0 * _lattice.cs2())) * _lattice._weights.unsqueeze(0) * H2.t()).clone();

    _pi_neq_flat = torch::empty({N, 9}, MooseTensor::floatTensorOptions());
  }

  // MRT Pre-allocations
  if (coll_dyn == 1 || coll_dyn == 3)
  {
    _m_neq_flat = torch::empty({N, _lattice._q}, MooseTensor::floatTensorOptions());

    if (!_is_dynamic_relaxation && coll_dyn == 1)
    {
      computeGlobalRelaxationMatrix();
      auto MSM = torch::mm(torch::mm(_lattice._M_inv, _global_relaxation_matrix), _lattice._M);
      _MSM_t = MSM.t().clone();
    }
  }

  // Smagorinsky Pre-allocations
  if (coll_dyn == 2 || coll_dyn == 3)
  {
    int Q = _lattice._q;
    auto zeros_q = torch::zeros({Q}, MooseTensor::intTensorOptions());
    auto ones_q = torch::ones({Q}, MooseTensor::intTensorOptions());

    auto ex_vec =
        torch::stack({_lattice._ex, zeros_q, zeros_q}, 1).to(MooseTensor::floatTensorOptions());
    auto ey_vec =
        torch::stack({zeros_q, _lattice._ey, zeros_q}, 1).to(MooseTensor::floatTensorOptions());

    torch::Tensor ez_vec;
    if (_dim == 2)
      ez_vec =
          torch::stack({ones_q, zeros_q, _lattice._ez}, 1).to(MooseTensor::floatTensorOptions());
    else
      ez_vec =
          torch::stack({zeros_q, zeros_q, _lattice._ez}, 1).to(MooseTensor::floatTensorOptions());

    auto outer_products = (ex_vec.unsqueeze(2).unsqueeze(3) * ey_vec.unsqueeze(1).unsqueeze(3) *
                           ez_vec.unsqueeze(1).unsqueeze(2))
                              .permute({0, 3, 1, 2});
    _outer_flat = outer_products.reshape({Q, 27}).clone();

    _local_relaxation_parameter =
        torch::empty(_tensor_problem.getLocalTensorShape({1}), MooseTensor::floatTensorOptions());
  }
}

template <int coll_dyn>
void
LBMCollisionDynamicsTempl<coll_dyn>::HermiteRegularization()
{
  const int64_t N = _fneq.numel() / _lattice._q;
  const int Q = _lattice._q;

  auto f_flat = _f.view({N, Q});
  auto feq_flat = _feq.view({N, Q});
  auto fneq_flat = _fneq.view({N, Q});

  torch::sub_out(fneq_flat, f_flat, feq_flat);
  torch::mm_out(_pi_neq_flat, fneq_flat, _C_mat);
  torch::mm_out(fneq_flat, _pi_neq_flat, _P_mat);
}

template <int coll_dyn>
void
LBMCollisionDynamicsTempl<coll_dyn>::computeRelaxationParameter()
{
  const int64_t N = _fneq.numel() / _lattice._q;
  const int64_t N_owned = ownedView(_f).numel() / _lattice._q;
  const int Q = _lattice._q;

  auto fneq_flat = _fneq.view({N, Q});

  // Multiply with pre-cached outer products [N, Q] @ [Q, 27] -> [N, 27]
  auto Q_tensor_flat = torch::mm(fneq_flat, _outer_flat);

  // Frobenius norm of flattened tensor (Norm over the 27 components directly)
  auto Q_mean = torch::norm(Q_tensor_flat, /*p=*/2, /*dim=*/1);

  // Mean density calculation: sum(rho) is mathematically identical to sum(f),
  // so we avoid allocating a density tensor entirely!
  if (_domain.comm().size() == 1)
  {
    const auto mean_density = torch::sum(ownedView(_f)) / static_cast<double>(N_owned);
    Q_mean.div_(mean_density * _lattice.cs2());
  }
  else
  {
    auto sum_density = torch::sum(ownedView(_f)).template item<double>();
    double num_points = static_cast<double>(N_owned);

    _domain.comm().sum(sum_density);
    _domain.comm().sum(num_points);
    _mean_density = sum_density / num_points;
    Q_mean.div_(_mean_density * _lattice.cs2());
  }

  auto t_sgs = sqrt(_C_s) * _delta_x / _lattice.cs();
  auto eta = _tau_0 / t_sgs;

  auto S = (-eta + torch::sqrt(eta * eta + 4.0 * Q_mean)) / (2.0 * t_sgs);

  auto relaxation_flat = (_tau_0 + _C_s * _delta_x * _delta_x * S / _lattice.cs2()).unsqueeze(1);

  _local_relaxation_parameter.view({N, 1}).copy_(relaxation_flat);
}

template <int coll_dyn>
void
LBMCollisionDynamicsTempl<coll_dyn>::computeLocalRelaxationMatrix()
{
  const int64_t N = _fneq.numel() / _lattice._q;
  const int Q = _lattice._q;

  // The relaxation matrix is diagonal, so only its diagonal is stored per node: [N, Q]
  if (!_local_relaxation_matrix.defined())
  {
    _local_relaxation_matrix = _lattice._S.diagonal().unsqueeze(0).expand({N, Q}).contiguous();
    for (int64_t sh_id = 0; sh_id < _lattice._id_kinematic_visc.size(0); sh_id++)
      _kinematic_visc_ids.push_back(_lattice._id_kinematic_visc[sh_id].template item<int64_t>());
  }

  auto inv_tau_flat = torch::reciprocal(_local_relaxation_parameter.view({N}));

  for (const auto idx : _kinematic_visc_ids)
    _local_relaxation_matrix.select(1, idx).copy_(inv_tau_flat);
}

template <int coll_dyn>
void
LBMCollisionDynamicsTempl<coll_dyn>::computeGlobalRelaxationMatrix()
{
  if (_tensor_problem.getTotalSteps() == 0)
  {
    _global_relaxation_matrix = _lattice._S.clone();
    _global_relaxation_matrix.index_put_({_lattice._id_kinematic_visc, _lattice._id_kinematic_visc},
                                         1.0 / _tau_0);
  }
}

template <>
void
LBMCollisionDynamicsTempl<0>::BGKDynamics()
{
  // u = feq + alpha * fneq in one pass (instead of copy + add)
  if (!_is_dynamic_relaxation && !_projection)
    // u = feq + alpha * (f - feq): one kernel, no fneq buffer
    torch::lerp_out(_u, _feq, _f, /*weight=*/1.0 - 1.0 / _tau_0);
  else if (!_is_dynamic_relaxation)
  {
    torch::add_out(_u, _feq, _fneq, /*alpha=*/1.0 - 1.0 / _tau_0);
  }
  else
  {
    torch::add_out(_u, _feq, _fneq);
    const int64_t N = _u.numel() / _lattice._q;
    auto tau_flat = _tau_tensor.view({N, 1});
    auto u_flat = _u.view({N, _lattice._q});
    auto fneq_flat = _fneq.view({N, _lattice._q});

    u_flat.addcdiv_(fneq_flat, tau_flat, /*value=*/-1.0);
  }

  _u_owned = ownedView(_u);
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}

template <>
void
LBMCollisionDynamicsTempl<1>::MRTDynamics()
{
  const int64_t N = _fneq.numel() / _lattice._q;
  const int Q = _lattice._q;

  auto fneq_flat = _fneq.view({N, Q});
  auto u_flat = _u.view({N, Q});

  // without projection feq + fneq == f
  if (!_is_dynamic_relaxation && !_projection)
    // u = f - fneq * MSM^T in a single gemm
    torch::addmm_out(u_flat, _f.view({N, Q}), fneq_flat, _MSM_t, /*beta=*/1.0, /*alpha=*/-1.0);
  else if (!_is_dynamic_relaxation)
  {
    torch::add_out(_u, _feq, _fneq);
    u_flat.addmm_(fneq_flat, _MSM_t, /*beta=*/1.0, /*alpha=*/-1.0);
  }
  else
  {
    // without projection feq + fneq == f
    if (_projection)
      torch::add_out(_u, _feq, _fneq);
    else
      _u.copy_(_f);
    torch::mm_out(_m_neq_flat, fneq_flat, _lattice._M.t());
    _m_neq_flat.mul_(_input_relaxation_matrix.view({N, Q}));
    // u_flat.addmm_(_m_neq_flat, _lattice._M_inv.t(), /*beta=*/1.0, /*alpha=*/-1.0);
    // fneq is no longer needed, reuse it for the correction instead of allocating
    torch::mm_out(fneq_flat, _m_neq_flat, _lattice._M_inv.t());
    u_flat.sub_(fneq_flat);
  }

  _u_owned = ownedView(_u);
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}

template <>
void
LBMCollisionDynamicsTempl<2>::SmagorinskyDynamics()
{
  computeRelaxationParameter();

  // without projection feq + fneq == f
  if (_projection)
    torch::add_out(_u, _feq, _fneq);
  else
    _u.copy_(_f);

  auto u_owned = ownedView(_u);
  auto fneq_owned = ownedView(_fneq);
  auto tau_owned = ownedView(_local_relaxation_parameter);
  u_owned.addcdiv_(fneq_owned, tau_owned, /*value=*/-1.0);

  _u_owned = u_owned;
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}

template <>
void
LBMCollisionDynamicsTempl<3>::SmagorinskyMRTDynamics()
{
  computeRelaxationParameter();
  computeLocalRelaxationMatrix();

  const int64_t N = _fneq.numel() / _lattice._q;
  const int Q = _lattice._q;

  auto fneq_flat = _fneq.view({N, Q});

  torch::mm_out(_m_neq_flat, fneq_flat, _lattice._M.t());

  // diagonal relaxation matrix: relax every moment with its own (local) rate
  _m_neq_flat.mul_(_local_relaxation_matrix);

  // without projection feq + fneq == f
  if (_projection)
    torch::add_out(_u, _feq, _fneq);
  else
    _u.copy_(_f);
  // _u.view({N, Q}).addmm_(_m_neq_flat, _lattice._M_inv.t(), /*beta=*/1.0, /*alpha=*/-1.0);
  // fneq is no longer needed, reuse it for the correction instead of allocating
  torch::mm_out(fneq_flat, _m_neq_flat, _lattice._M_inv.t());
  _u.view({N, Q}).sub_(fneq_flat);

  _u_owned = ownedView(_u);
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}

template <int coll_dyn>
void
LBMCollisionDynamicsTempl<coll_dyn>::computeBuffer()
{
  if (_projection)
    HermiteRegularization();
  else if (_fneq.defined())
    torch::sub_out(_fneq, _f, _feq);

  switch (coll_dyn)
  {
    case 0:
      BGKDynamics();
      break;
    case 1:
      MRTDynamics();
      break;
    case 2:
      SmagorinskyDynamics();
      break;
    case 3:
      SmagorinskyMRTDynamics();
      break;
    default:
      mooseError("Undefined template value");
  }
}

template class LBMCollisionDynamicsTempl<0>;
template class LBMCollisionDynamicsTempl<1>;
template class LBMCollisionDynamicsTempl<2>;
template class LBMCollisionDynamicsTempl<3>;
