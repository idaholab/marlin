/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "FFTMechanics.h"
#include "DomainAction.h"
#include "MooseError.h"
#include "MarlinUtils.h"
#include "GradientOperator.h"
#include "Conversion.h"
#include <ATen/TensorIndexing.h>
#include <ATen/core/TensorBody.h>
#include <ATen/ops/unsqueeze_ops.h>
#include <util/Optional.h>
#include <cmath>

registerMooseObject("MarlinApp", FFTMechanics);

InputParameters
FFTMechanics::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription("Finite strain FFT mechanics solve (Newton-Krylov on the deformation "
                             "gradient field). Updates the coupled buffer holding the "
                             "deformation gradient tensor.");
  params.addRequiredParam<TensorInputBufferName>("K", "Bulk modulus");
  params.addParam<TensorInputBufferName>(
      "mu", "Shear modulus (required for `preconditioner = REFERENCE_MATERIAL`)");
  params.addParam<Real>("l_tol", 1e-2, "Linear congugate gradient solve tolerance");
  params.addParam<unsigned int>("l_max_its",
                                "Maximum number of congugate gradient solve iterations");
  params.addParam<Real>("nl_rel_tol", 1e-5, "Nonlinear solve relative tolerance");
  params.addParam<Real>("nl_abs_tol", 1e-8, "Nonlinear solve absolute tolerance");
  params.addParam<unsigned int>("nl_max_its", 100, "Maximum number of nonlinear solve iterations");
  params.addParam<TensorInputBufferName>("stress", "stress", "Computed stress");
  params.addParam<TensorInputBufferName>("tangent_operator", "dstressdstrain", "Tangent operator");
  params.addRequiredParam<TensorComputeName>("constitutive_model",
                                             "Tensor compute for the constitutive model (computes "
                                             "stress from displacement gradeint tensor)");
  params.addParam<TensorInputBufferName>("applied_macroscopic_strain",
                                         "Applied macroscopic strain");
  params.addParam<TensorInputBufferName>("F", "F", "Deformation gradient tensor.");
  params.addParam<bool>("verbose", false, "Print non-linear residuals.");
  MooseEnum preconditioner("NONE REFERENCE_MATERIAL", "REFERENCE_MATERIAL");
  params.addParam<MooseEnum>(
      "preconditioner",
      preconditioner,
      "REFERENCE_MATERIAL: Newton-PCG on the stress residual, preconditioned with the Green "
      "operator of a homogeneous isotropic reference medium built from the averages of `K` and "
      "`mu`. Convergence is measured on the strain like energy norm of the equilibrium residual, "
      "sqrt(<r, Gamma0 r> / (N mu0)) with the average shear modulus mu0, which is independent of "
      "the units of the moduli. NONE: projection scheme of de Geus et al. (unpreconditioned CG on "
      "the "
      "projected tangent, convergence measured on the norm of the Newton update).");
  params.addParam<MooseEnum>(
      "gradient_operator",
      GradientOperator::options(),
      "Discrete gradient. ROTATED: Willot's rotated finite difference scheme, which suppresses "
      "ringing at sharp/high contrast interfaces. FOURIER: spectral derivative (Nyquist modes of "
      "even grids are excluded).");
  params.addParam<unsigned int>(
      "max_backtracks",
      8,
      "Maximum number of Newton step halvings in the REFERENCE_MATERIAL solver. A step is halved "
      "while it more than doubles the residual norm (0 always takes the full step).");
  return params;
}

FFTMechanics::FFTMechanics(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _tK(getInputBuffer("K")),
    _tmu(isParamValid("mu") ? &getInputBuffer("mu") : nullptr),
    _r2_shape(_domain.getValueShape({_dim, _dim})),
    _tF(getInputBuffer<>("F")),
    _tP(getInputBuffer("stress")),
    _tK4(getInputBuffer("tangent_operator")),
    _l_tol(getParam<Real>("l_tol")),
    _l_max_its(isParamValid("l_max_its") ? getParam<unsigned int>("l_max_its")
                                         : _domain.getNumberOfCells()),
    _nl_rel_tol(getParam<Real>("nl_rel_tol")),
    _nl_abs_tol(getParam<Real>("nl_abs_tol")),
    _nl_max_its(getParam<unsigned int>("nl_max_its")),
    _constitutive_model(getCompute("constitutive_model")),
    _applied_macroscopic_strain(isParamValid("applied_macroscopic_strain")
                                    ? &getInputBuffer("applied_macroscopic_strain")
                                    : nullptr),
    _verbose(getParam<bool>("verbose")),
    _preconditioner(getParam<MooseEnum>("preconditioner") == "NONE"
                        ? Preconditioner::NONE
                        : Preconditioner::REFERENCE_MATERIAL),
    _max_backtracks(getParam<unsigned int>("max_backtracks")),
    _gradient_operator(getParam<MooseEnum>("gradient_operator"))
{
  if (_preconditioner == Preconditioner::REFERENCE_MATERIAL && !_tmu)
    paramError("mu", "The shear modulus is required to build the reference medium.");

  // discrete gradient wave vectors (zero for the modes excluded from the fluctuation space)
  const auto q = GradientOperator::waveVector(_domain, _gradient_operator);
  const auto q2 = torch::sum(q * q, -1, true);
  const auto zero = q2 == 0;
  _inv_q2 = torch::where(zero, torch::zeros_like(q2), 1.0 / torch::where(zero, 1.0, q2));
  _q = q.to(MooseTensor::complexFloatTensorOptions());
}

void
FFTMechanics::check()
{
  for (const std::string param : {"stress", "tangent_operator"})
  {
    const auto & name = getParam<TensorInputBufferName>(param);
    if (!_constitutive_model.getSuppliedItems().count(name))
      paramError("constitutive_model", "does not provide the ", param, " buffer '", name, "'.");
  }
}

void
FFTMechanics::computeBuffer()
{
  if (_preconditioner == Preconditioner::NONE)
    solveProjection();
  else
    solveReferencePCG();
}

torch::Tensor
FFTMechanics::applyGreen(const torch::Tensor & tau) const
{
  // (Gamma0 tau)_ij = N_ik tau_kl q_l q_j with the reference acoustic tensor inverse
  // N_ik = 1/(mu0 q^2) * (delta_ik - (lambda0+mu0)/(lambda0+2 mu0) q_i q_k / q^2)
  // (mu0 = 1 and lambda0 = -mu0 reduce this to the compatibility projection)
  const auto t = torch::einsum("...kl,...l->...k", {_domain.fft(tau), _q});
  const auto v = (_inv_q2 / _ref_mu) * (t - (_ref_c * _inv_q2) * _q * torch::sum(_q * t, -1, true));
  return _domain.ifft(torch::einsum("...i,...j->...ij", {v, _q}));
}

void
FFTMechanics::solveReferencePCG()
{
  using namespace MooseTensor;

  const auto dot = [&](const torch::Tensor & a, const torch::Tensor & b)
  { return _domain.allreduceSum(torch::sum(a * b)).cpu().item<double>(); };
  const auto K_dF = [&](const torch::Tensor & dF) { return trans2(ddot42(_tK4, trans2(dF))); };

  // isotropic reference medium from the average moduli
  const auto K0 = _domain.average(_tK).cpu().item<double>();
  const auto mu0 = _domain.average(*_tmu).cpu().item<double>();
  const auto lambda0 = K0 - 2.0 / 3.0 * mu0;
  if (mu0 <= 0.0 || lambda0 + 2.0 * mu0 <= 0.0)
    mooseError("The average moduli do not define a positive definite reference medium.");
  _ref_mu = mu0;
  _ref_c = (lambda0 + mu0) / (lambda0 + 2.0 * mu0);

  // trial state: apply the macroscopic increment homogeneously
  _u = _applied_macroscopic_strain ? _tF + _applied_macroscopic_strain->expand(_r2_shape) : _tF;
  _constitutive_model.computeBuffer();

  // stress residual, preconditioned residual, and squared energy norm of the residual
  auto r = -_tP;
  auto z = applyGreen(r);
  auto rz = dot(r, z);

  // Residual norm sqrt(<r, Gamma0 r> / (N mu0)). <r, Gamma0 r> is an energy density (stress
  // squared over modulus); dividing by the reference shear modulus makes the norm strain like, so
  // that the absolute tolerance does not depend on the units of the moduli.
  const Real norm_scale = _domain.getNumberOfCells() * mu0;
  const auto rho0 = std::sqrt(std::max(rz, 0.0) / norm_scale);
  unsigned int linear_its = 0;
  unsigned int stalled = 0;
  Real rz_last = 0.0;
  // step length and linear solve truncation of the previous Newton iteration (for reporting)
  Real step = 1.0;
  bool truncated = false;
  const bool single_precision = _tP.scalar_type() == torch::kFloat32;

  for (unsigned int iiter = 0;; ++iiter)
  {
    if (!std::isfinite(rz))
      mooseError("Non-finite residual in the mechanics solve. The constitutive model may have "
                 "rejected the deformation state (e.g. an inverted cell); try a smaller load "
                 "increment.");
    const auto rho = std::sqrt(std::max(rz, 0.0) / norm_scale);

    if (_verbose)
      _console << iiter << " |R|=" << rho << "\t|R/R0|=" << (rho0 > 0.0 ? rho / rho0 : 0.0)
               << "\tlinear its=" << linear_its << (step < 1.0 ? "\tstep=" : "")
               << (step < 1.0 ? Moose::stringify(step) : "")
               << (truncated ? "\tnegative curvature" : "") << std::endl;

    if (rho <= _nl_abs_tol || rho <= _nl_rel_tol * rho0)
      break;

    // Round-off floor (single precision only, where it is reached well above 1e-8): accept a
    // residual that has stopped decreasing if it is within two orders of magnitude of the
    // requested tolerance. In double precision a stalled iteration is never accepted.
    // 0.81 = 0.9^2: rz is the squared norm, so an iteration counts as stalled if it reduced the
    // residual norm by less than 10%
    stalled = (iiter > 0 && rz > 0.81 * rz_last) ? stalled + 1 : 0;
    rz_last = rz;
    if (single_precision && stalled >= 2 &&
        rho <= 100.0 * std::max(_nl_abs_tol, _nl_rel_tol * rho0))
    {
      _console << "FFTMechanics '" << name()
               << "': residual stagnated at the single precision round-off floor (|R|=" << rho
               << ", |R/R0|=" << (rho0 > 0.0 ? rho / rho0 : 0.0)
               << "), accepting the solution above the requested tolerance." << std::endl;
      break;
    }

    if (iiter >= _nl_max_its)
      paramError("nl_max_its",
                 "Exceeded the maximum number of nonlinear iterations without converging.");

    // PCG for K4 : x = r on the space of compatible fields. All iterates are compatible, so
    // neither the residual nor the tangent action needs to be projected.
    auto x = torch::zeros_like(r);
    auto p = z;
    const auto rz0 = rz;
    truncated = false;
    for (unsigned int k = 0; k < _l_max_its; ++k)
    {
      const auto Kp = K_dF(p);
      linear_its++;
      const auto pKp = dot(p, Kp);
      if (pKp <= 0.0)
      {
        // negative curvature: truncate (on the first iteration take a reference medium step)
        truncated = true;
        if (k == 0)
          x = p;
        break;
      }
      const auto alpha = rz / pKp;
      x = x + alpha * p;
      r = r - alpha * Kp;
      z = applyGreen(r);
      const auto rz_new = dot(r, z);
      if (rz_new <= _l_tol * _l_tol * rz0)
        break;
      p = z + (rz_new / rz) * p;
      rz = rz_new;
    }

    // Update deformation gradient, stress, and tangent. The step is halved while the residual
    // energy norm more than doubles (or is not finite). Strict descent is deliberately not
    // enforced: for non-convex energies it stalls the iteration in tiny steps. The accepted
    // residual is reused, so a full step costs nothing extra.
    const auto F_old = _u;
    step = 1.0;
    for (unsigned int bt = 0;; ++bt)
    {
      _u = F_old + step * x;
      _constitutive_model.computeBuffer();
      r = -_tP;
      z = applyGreen(r);
      rz = dot(r, z);
      if (bt >= _max_backtracks || (std::isfinite(rz) && rz <= 4.0 * rz0))
        break;
      step *= 0.5;
    }
  }
}

void
FFTMechanics::solveProjection()
{
  using namespace MooseTensor;

  // compatibility projection
  _ref_mu = 1.0;
  _ref_c = 0.0;

  const auto K_dF = [&](const torch::Tensor & dF) { return trans2(ddot42(_tK4, trans2(dF))); };
  const auto G_K_dF = [&](const torch::Tensor & dF) { return applyGreen(K_dF(dF)); };
  const auto reduce_sum = [&](const torch::Tensor & t) { return _domain.allreduceSum(t); };
  const auto global_norm = [&](const torch::Tensor & r)
  { return std::sqrt(reduce_sum(torch::sum(r * r)).cpu().item<double>()); };

  // stress and tangent at the start of the step
  _u = _tF;
  _tensor_problem.runCompute(_constitutive_model);

  const auto non_finite_error = [&]()
  {
    mooseError("Non-finite stress or update in the mechanics solve. The constitutive model may "
               "have rejected the deformation state (e.g. an inverted cell); try a smaller load "
               "increment or `preconditioner = REFERENCE_MATERIAL`, which backtracks.");
  };

  // residual of the start state plus the macroscopic increment distributed through the tangent
  auto b = -applyGreen(_tP);
  if (_applied_macroscopic_strain)
  {
    const auto DbarF = _applied_macroscopic_strain->expand(_r2_shape);
    b = b - G_K_dF(DbarF);
    _u = _u + DbarF;
  }

  if (!std::isfinite(global_norm(b)))
    non_finite_error();

  const auto Fn = global_norm(_u);

  unsigned int linear_its = 0;
  for (unsigned int iiter = 0;; ++iiter)
  {
    // every linear solve starts from zero (the previous Newton update is a poor initial guess)
    const auto [dF, iterations, lnorm] = conjugateGradientSolve(
        G_K_dF,
        b,
        torch::Tensor(),
        _l_tol,
        _l_max_its,
        [](const torch::Tensor & r) { return r; },
        reduce_sum);
    linear_its += iterations;

    // update deformation gradient, stress, tangent, and residual
    _u = _u + dF;
    _tensor_problem.runCompute(_constitutive_model);
    b = -applyGreen(_tP);

    // A rejected state (non-finite stress) must stop the solve here: it would neither be caught
    // by the convergence check on the update below, nor terminate the next linear solve.
    const auto anorm = global_norm(dF);
    const auto rnorm = anorm / Fn;
    if (!std::isfinite(anorm) || !std::isfinite(global_norm(b)))
      non_finite_error();

    if (_verbose)
      _console << iiter << " |dF|=" << anorm << "\t|dF|/|F|=" << rnorm
               << "\tlinear its=" << linear_its << std::endl;

    // Check convergence on the Newton update. The first update is the linearized response to the
    // load increment, so at least one corrective iteration is always performed.
    if (iiter > 0 && (rnorm < _nl_rel_tol || anorm < _nl_abs_tol))
      break;

    if (iiter >= _nl_max_its)
      paramError("nl_max_its",
                 "Exceeded the maximum number of nonlinear iterations without converging.");
  }
}
