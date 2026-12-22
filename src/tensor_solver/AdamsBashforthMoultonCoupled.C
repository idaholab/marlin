/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "AdamsBashforthMoultonCoupled.h"
#include "TensorProblem.h"
#include "DomainAction.h"

#include <array>

registerMooseObject("MarlinApp", AdamsBashforthMoultonCoupled);

InputParameters
AdamsBashforthMoultonCoupled::validParams()
{
  InputParameters params = SplitOperatorBase::validParams();
  params.addClassDescription("Coupled Adams-Bashforth-Moulton solver with dense linear operator "
                             "and batched torch solve in reciprocal space.");

  params.addParam<unsigned int>("substeps", 1, "semi-implicit substeps per time step.");
  params.addRangeCheckedParam<std::size_t>("predictor_order",
                                           2,
                                           "predictor_order > 0 & predictor_order <= " +
                                               Moose::stringify(max_order),
                                           "Order of the Adams-Bashforth predictor.");
  params.addRangeCheckedParam<std::size_t>("corrector_order",
                                           2,
                                           "corrector_order > 0 & corrector_order <= " +
                                               Moose::stringify(max_order),
                                           "Order of the Adams-Moulton corrector.");
  params.addParam<std::size_t>(
      "corrector_steps", 0, "Number of Adams-Moulton corrector steps (0 disables the corrector).");

  // Off-diagonal linear operator specification
  params.addParam<std::vector<unsigned int>>("linear_offdiag_rows", {}, "Row indices for L_ij.");
  params.addParam<std::vector<unsigned int>>("linear_offdiag_cols", {}, "Column indices for L_ij.");
  params.addParam<std::vector<TensorInputBufferName>>(
      "linear_offdiag", {}, "Off-diagonal linear operator buffers.");
  params.addParam<bool>("assume_symmetric",
                        false,
                        "Mirror off-diagonal entries (i,j) into (j,i) if not explicitly provided.");

  return params;
}

AdamsBashforthMoultonCoupled::AdamsBashforthMoultonCoupled(const InputParameters & parameters)
  : SplitOperatorBase(parameters),
    _substeps(getParam<unsigned int>("substeps")),
    _predictor_order(getParam<std::size_t>("predictor_order") - 1),
    _corrector_order(getParam<std::size_t>("corrector_order") - 1),
    _corrector_steps(getParam<std::size_t>("corrector_steps")),
    _assume_symmetric(getParam<bool>("assume_symmetric")),
    _L_offdiag_indices(
        getParam<unsigned int, unsigned int>("linear_offdiag_rows", "linear_offdiag_cols")),
    _L_offdiag_names(getParam<std::vector<TensorInputBufferName>>("linear_offdiag")),
    _sub_dt(_tensor_problem.subDt()),
    _sub_time(_tensor_problem.subTime())
{
  // request history consistent with chosen orders
  const auto history = std::max(_predictor_order, _corrector_order);
  getVariables(history);

  if (_L_offdiag_indices.size() != _L_offdiag_names.size())
    paramError("linear_offdiag",
               "'linear_offdiag_rows', 'linear_offdiag_cols', and 'linear_offdiag' must all have "
               "the same length.");

  const auto N = _variables.size();
  for (const auto & [i, j] : _L_offdiag_indices)
  {
    if (i >= N)
      paramError("linear_offdiag_rows", "Off-diagonal indices out of range.");
    if (j >= N)
      paramError("linear_offdiag_cols", "Off-diagonal indices out of range.");
  }

  for (const auto & name : _L_offdiag_names)
    _L_offdiag_buffer.push_back(&getInputBufferByName(name));
}

void
AdamsBashforthMoultonCoupled::substep()
{
  // re-evaluate the solve compute
  _tensor_problem.runCompute(*_compute);
  forwardBuffers();

  // Adams–Bashforth coefficients (zero-padded)
  constexpr std::array<std::array<double, max_order>, max_order> beta = {{
      {1.0, 0.0, 0.0, 0.0, 0.0},                                                         // AB1
      {3.0 / 2.0, -1.0 / 2.0, 0.0, 0.0, 0.0},                                            // AB2
      {23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0, 0.0, 0.0},                                 // AB3
      {55.0 / 24.0, -59.0 / 24.0, 37.0 / 24.0, -9.0 / 24.0, 0.0},                        // AB4
      {1901.0 / 720.0, -2774.0 / 720.0, 2616.0 / 720.0, -1274.0 / 720.0, 251.0 / 720.0}, // AB5
  }};

  // Adams–Moulton coefficients (zero-padded)
  constexpr std::array<std::array<double, max_order>, max_order> alpha = {{
      {1.0, 0.0, 0.0, 0.0, 0.0},                                                    // AM1
      {0.5, 0.5, 0.0, 0.0, 0.0},                                                    // AM2
      {5.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0, 0.0, 0.0},                              // AM3
      {9.0 / 24.0, 19.0 / 24.0, -5.0 / 24.0, 1.0 / 24.0, 0.0},                      // AM4
      {251.0 / 720.0, 646.0 / 720.0, -264.0 / 720.0, 106.0 / 720.0, -19.0 / 720.0}, // AM5
  }};

  const bool dt_changed = (_dt != _dt_old);

  const auto N = _variables.size();
  if (N == 0)
    return;

  // the entries of L, row i and column j at i * N + j (nullptr: zero)
  std::vector<const torch::Tensor *> L(N * N, nullptr);
  for (const auto i : make_range(N))
    L[i * N + i] = _variables[i]._linear_reciprocal;
  for (const auto k : index_range(_L_offdiag_buffer))
  {
    const auto & [i, j] = _L_offdiag_indices[k];
    L[i * N + j] = _L_offdiag_buffer[k];
    if (_assume_symmetric && i != j && !L[j * N + i])
      L[j * N + i] = _L_offdiag_buffer[k];
  }

  // a real L (e.g. diffusion) is solved for the real and imaginary parts of the right-hand side as
  // two real right-hand sides, a complex one in the complex dtype of the reciprocal buffers
  const auto & ubar0 = _variables[0]._reciprocal_buffer;
  bool complex_L = false;
  for (const auto * entry : L)
    complex_L = complex_L || (entry && entry->is_complex());
  const auto dtype = complex_L ? ubar0.scalar_type() : c10::toRealValueType(ubar0.scalar_type());
  const auto zero = torch::zeros(ubar0.sizes(), ubar0.options().dtype(dtype));

  // A = I - dt L as [grid..., N, N] (re-assembled for the corrector, as L may depend on the state
  // or the time)
  auto assembleSystem = [&]()
  {
    std::vector<torch::Tensor> rows;
    rows.reserve(N);
    for (const auto i : make_range(N))
    {
      std::vector<torch::Tensor> cols;
      cols.reserve(N);
      for (const auto j : make_range(N))
        cols.push_back(L[i * N + j] ? L[i * N + j]->to(dtype) : zero);
      // [grid..., N]: the columns of row i
      rows.push_back(torch::stack(cols, -1));
    }
    // [grid..., N, N]: the rows along the second to last axis
    return torch::eye(N, zero.options()) - _sub_dt * torch::stack(rows, -2);
  };

  // solve A ubar = rhs at every wavenumber (one batched solve) and update the real-space variables
  auto solve = [&](const torch::Tensor & A, const std::vector<torch::Tensor> & rhs)
  {
    // [grid..., N]
    const auto b = torch::stack(rhs, -1);
    const auto x = complex_L ? at::linalg_solve(A, b, true)
                             : torch::view_as_complex(
                                   at::linalg_solve(A, torch::view_as_real(b), true).contiguous());
    const auto ubar = torch::unbind(x, -1);
    for (const auto i : make_range(N))
      _variables[i]._buffer = _domain.ifft(ubar[i]);
  };

  // Predictor: the Adams-Bashforth right-hand side per variable
  std::vector<torch::Tensor> rhs(N);
  for (const auto i : make_range(N))
  {
    const auto & reciprocal_buffer = _variables[i]._reciprocal_buffer;
    const auto & nonlinear_reciprocal = _variables[i]._nonlinear_reciprocal;
    const auto & old_nonlinear_reciprocal = _variables[i]._old_nonlinear_reciprocal;

    const auto n_old = old_nonlinear_reciprocal.size();
    const auto order =
        std::min(_substep < _predictor_order && dt_changed ? 0 : n_old, _predictor_order);

    rhs[i] = reciprocal_buffer + (_sub_dt * beta[order][0]) * nonlinear_reciprocal;
    for (const auto j : make_range(order))
      rhs[i] += (_sub_dt * beta[order][j + 1]) * old_nonlinear_reciprocal[j];
  }
  solve(assembleSystem(), rhs);

  // Corrector (optional)
  if (!_corrector_steps)
    return;

  // the corrector evaluates the nonlinear terms at the new time
  _sub_time += _sub_dt;

  // ubar and the nonlinear terms at t_n
  std::vector<torch::Tensor> ubar_n(N);
  std::vector<torch::Tensor> N_n(N);
  for (const auto i : make_range(N))
  {
    ubar_n[i] = _variables[i]._reciprocal_buffer;
    N_n[i] = _variables[i]._nonlinear_reciprocal;
  }

  for (std::size_t j_corr = 0; j_corr < _corrector_steps; ++j_corr)
  {
    // recompute the nonlinearity with the predicted values
    _tensor_problem.runCompute(*_compute);
    forwardBuffers();

    // Adams-Moulton right-hand side; for the first order corrector (order 0) the predictor stands,
    // as in AdamsBashforthMoulton
    bool correct = false;
    for (const auto i : make_range(N))
    {
      const auto & nonlinear_pred = _variables[i]._nonlinear_reciprocal;
      const auto & old_nonlinear = _variables[i]._old_nonlinear_reciprocal;
      const auto n_old = old_nonlinear.size();

      const auto order =
          std::min(_substep < _corrector_order && dt_changed ? 1 : n_old + 1, _corrector_order);
      if (order == 0)
        continue;
      correct = true;

      rhs[i] = ubar_n[i] + (_sub_dt * alpha[order][0]) * nonlinear_pred +
               (_sub_dt * alpha[order][1]) * N_n[i];
      for (const auto jj : make_range(order - 1))
        rhs[i] += (_sub_dt * alpha[order][jj + 2]) * old_nonlinear[jj];
    }
    if (correct)
      solve(assembleSystem(), rhs);
  }

  // TensorSolver::computeBuffer advances the substep time
  _sub_time -= _sub_dt;
}
