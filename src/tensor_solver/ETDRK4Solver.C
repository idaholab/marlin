/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "ETDRK4Solver.h"
#include "TensorProblem.h"
#include "DomainAction.h"

#include <array>

registerMooseObject("MarlinApp", ETDRK4Solver);

InputParameters
ETDRK4Solver::validParams()
{
  InputParameters params = SplitOperatorBase::validParams();
  params.addClassDescription("Fourth-order exponential time differencing solver.");
  return params;
}

ETDRK4Solver::ETDRK4Solver(const InputParameters & parameters) : SplitOperatorBase(parameters)
{
  getVariables(1);
}

void
ETDRK4Solver::substep()
{
  _tensor_problem.runCompute(*_compute);
  forwardBuffers();

  auto evaluate_nonlinear = [&](const std::vector<torch::Tensor> & ubar_stage)
  {
    for (const auto i : index_range(_variables))
      _variables[i]._buffer = _domain.ifft(ubar_stage[i]);

    _tensor_problem.runCompute(*_compute);
    forwardBuffers();

    std::vector<torch::Tensor> nonlinear(_variables.size());
    for (const auto i : index_range(_variables))
      nonlinear[i] = _variables[i]._nonlinear_reciprocal;

    return nonlinear;
  };

  std::vector<torch::Tensor> ubar_n(_variables.size());
  std::vector<torch::Tensor> linear(_variables.size());
  std::vector<torch::Tensor> nonlinear1(_variables.size());

  _cache.resize(_variables.size());
  for (const auto i : index_range(_variables))
  {
    ubar_n[i] = _variables[i]._reciprocal_buffer;
    nonlinear1[i] = _variables[i]._nonlinear_reciprocal;

    if (_variables[i]._linear_reciprocal)
      linear[i] = *_variables[i]._linear_reciprocal;
    else if (_cache[i].L.defined() && _cache[i].L.sizes() == ubar_n[i].sizes())
      linear[i] = _cache[i].L;
    else
      linear[i] = torch::zeros_like(ubar_n[i]);
  }

  // the coefficients are rebuilt only when h or the values of L change; the full comparison runs
  // only after a write to L (new storage, or an in-place write that bumps the version)
  std::vector<const Coefficients *> c(_variables.size());
  for (const auto i : index_range(_variables))
  {
    auto & cached = _cache[i];
    const auto & L = linear[i];
    const bool written =
        !cached.L.defined() || !L.is_same(cached.L) || L._version() != cached.version;
    if (_sub_dt != cached.h || (written && !(cached.L.defined() && torch::equal(L, cached.L))))
      cached.c = coefficients(L, _sub_dt);
    cached.L = L;
    cached.version = L._version();
    cached.h = _sub_dt;
    c[i] = &cached.c;
  }

  std::vector<torch::Tensor> ubar_a(_variables.size());
  std::vector<torch::Tensor> ubar_b(_variables.size());
  std::vector<torch::Tensor> ubar_c(_variables.size());

  // Cox and Matthews (2002), eq. (26)-(29), with h = dt and z = L h
  for (const auto i : index_range(_variables))
    ubar_a[i] = c[i]->exp_half * ubar_n[i] + c[i]->q * nonlinear1[i];

  // the stages are evaluated at their own times, t + h/2 and t + h
  const Real t = _sub_time;
  _sub_time = t + _sub_dt / 2.0;
  const auto nonlinear_a = evaluate_nonlinear(ubar_a);

  for (const auto i : index_range(_variables))
    ubar_b[i] = c[i]->exp_half * ubar_n[i] + c[i]->q * nonlinear_a[i];

  const auto nonlinear_b = evaluate_nonlinear(ubar_b);

  for (const auto i : index_range(_variables))
    ubar_c[i] = c[i]->exp_half * ubar_a[i] + c[i]->q * (2.0 * nonlinear_b[i] - nonlinear1[i]);

  _sub_time = t + _sub_dt;
  const auto nonlinear_c = evaluate_nonlinear(ubar_c);
  _sub_time = t;

  for (const auto i : index_range(_variables))
  {
    auto ubar = c[i]->exp * ubar_n[i] + c[i]->f1 * nonlinear1[i] +
                2.0 * c[i]->f2 * (nonlinear_a[i] + nonlinear_b[i]) + c[i]->f3 * nonlinear_c[i];

    _variables[i]._buffer = _domain.ifft(ubar);
  }
}

ETDRK4Solver::Coefficients
ETDRK4Solver::coefficients(const torch::Tensor & L, Real h)
{
  const auto z = L * h;
  Coefficients c;
  c.exp = torch::exp(z);
  c.exp_half = torch::exp(z / 2.0);

  // the closed forms cancel catastrophically for small |z| (f1, f2, f3 -> h/6, q -> h/2), so for
  // |z| < 1 the Taylor series in z is used, 20 terms (round-off accurate in double there):
  // f1 = h sum (n+1)^2 z^n/(n+3)!, f2 = h sum (n+1) z^n/(n+3)!, f3 = h sum (1-n) z^n/(n+3)!,
  // q = h sum z^n/(2^(n+1) (n+1)!)
  const auto small = z.abs() < 1.0;
  const auto zc = torch::where(small, torch::ones_like(z), z);
  const auto zc3 = zc * zc * zc;
  const auto exp_c = torch::where(small, torch::exp(zc), c.exp);
  c.f1 = h * (-4.0 - zc + exp_c * (4.0 - 3.0 * zc + zc * zc)) / zc3;
  c.f2 = h * (2.0 + zc + exp_c * (zc - 2.0)) / zc3;
  c.f3 = h * (-4.0 - 3.0 * zc - zc * zc + exp_c * (4.0 - zc)) / zc3;
  c.q = h * (torch::exp(zc / 2.0) - 1.0) / zc;
  if (!small.any().item<bool>())
    return c;

  constexpr int terms = 20;
  // 1/(n+3)! and 1/(2^(n+1) (n+1)!)
  std::array<Real, terms> inv3, invq;
  inv3[0] = 1.0 / 6.0;
  invq[0] = 0.5;
  for (const auto n : make_range(1, terms))
  {
    inv3[n] = inv3[n - 1] / Real(n + 3);
    invq[n] = invq[n - 1] / Real(2 * (n + 1));
  }

  const auto zs = torch::where(small, z, torch::zeros_like(z));
  auto s1 = torch::zeros_like(zs), s2 = torch::zeros_like(zs), s3 = torch::zeros_like(zs),
       sq = torch::zeros_like(zs);
  // Horner, highest power first
  for (int n = terms - 1; n >= 0; --n)
  {
    s1 = s1 * zs + Real((n + 1) * (n + 1)) * inv3[n];
    s2 = s2 * zs + Real(n + 1) * inv3[n];
    s3 = s3 * zs + Real(1 - n) * inv3[n];
    sq = sq * zs + invq[n];
  }

  c.f1 = torch::where(small, h * s1, c.f1);
  c.f2 = torch::where(small, h * s2, c.f2);
  c.f3 = torch::where(small, h * s3, c.f3);
  c.q = torch::where(small, h * sq, c.q);
  return c;
}
