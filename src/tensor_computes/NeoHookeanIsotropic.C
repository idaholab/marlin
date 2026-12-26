/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "NeoHookeanIsotropic.h"
#include "MarlinUtils.h"
#include <limits>

registerMooseObject("MarlinApp", NeoHookeanIsotropic);

InputParameters
NeoHookeanIsotropic::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription(
      "Compressible Neo-Hookean hyperelastic isotropic constitutive model with a polyconvex "
      "energy (plane strain in 2D). Computes the first Piola-Kirchhoff stress and its tangent.");
  params.addRequiredParam<TensorInputBufferName>("F", "Deformation gradient tensor");
  params.addRequiredParam<TensorInputBufferName>("mu", "Shear modulus");
  params.addRequiredParam<TensorInputBufferName>("K", "Bulk modulus");
  params.addParam<TensorOutputBufferName>("tangent_operator", "dstressdstrain", "Tangent operator");
  params.addParam<TensorOutputBufferName>(
      "out_of_plane_stress", "Out-of-plane normal Cauchy stress (2D plane strain only)");
  return params;
}

NeoHookeanIsotropic::NeoHookeanIsotropic(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _tI4(MooseTensor::unsqueeze0(
        torch::einsum("il,jk",
                      {torch::eye(_dim, MooseTensor::floatTensorOptions()),
                       torch::eye(_dim, MooseTensor::floatTensorOptions())}),
        _dim)),
    _tF(getInputBuffer("F")),
    _tmu(getInputBuffer("mu")),
    _tK(getInputBuffer("K")),
    _tK4(getOutputBuffer("tangent_operator")),
    _szz(isParamValid("out_of_plane_stress") ? &getOutputBuffer("out_of_plane_stress") : nullptr)
{
  if (_szz && _dim != 2)
    paramError("out_of_plane_stress", "Only applicable to 2D problems.");
}

void
NeoHookeanIsotropic::computeBuffer()
{
  using namespace MooseTensor;

  // W = mu/2 (I1 - 3 - 2 ln J) + lambda/2 (J - 1)^2 with lambda = K - 2/3 mu. In 2D this is the
  // plane strain restriction (F_zz = 1), for which all in-plane expressions are unchanged.
  const auto lambda = _tK - 2.0 / 3.0 * _tmu;
  const auto r2 = [](const torch::Tensor & t) { return t.unsqueeze(-1).unsqueeze(-1); };
  const auto r4 = [&r2](const torch::Tensor & t) { return r2(r2(t)); };

  // The energy is undefined for J <= 0. Those cells are evaluated at the identity (a singular F
  // would make the batched inverse throw) and flagged with a non-finite stress below.
  const auto admissible = torch::linalg_det(_tF) > 0.0;
  const auto F = torch::where(r2(admissible), _tF, torch::eye(_dim, _tF.options()));
  const auto J = torch::linalg_det(F);
  const auto Finv = torch::linalg_inv(F);

  // P = mu (F - F^-T) + lambda J (J - 1) F^-T
  const auto vol = lambda * J * (J - 1.0);
  const auto P = r2(_tmu) * F + r2(vol - _tmu) * trans2(Finv);

  // The expression for P stays finite for J < 0. Flag inverted and collapsed cells with a
  // non-finite stress so that the mechanics solve rejects the state (and backtracks) instead of
  // converging on the unphysical branch.
  _u = torch::where(r2(admissible), P, torch::full_like(P, std::numeric_limits<Real>::quiet_NaN()));

  // dP_iJ/dF_kL = mu d_ik d_JL + (mu - lambda J (J-1)) Finv_Li Finv_Jk
  //               + lambda J (2J - 1) Finv_Ji Finv_Lk,
  // stored in the convention of the mechanics solve, K4_ijkl = dP_ji/dF_kl
  _tK4 = r4(_tmu) * _tI4 + r4(_tmu - vol) * torch::einsum("...lj,...ik->...ijkl", {Finv, Finv}) +
         r4(lambda * J * (2.0 * J - 1.0)) * torch::einsum("...ij,...lk->...ijkl", {Finv, Finv});

  // sigma_zz = P_zz / J = lambda (J - 1)
  if (_szz)
    *_szz = lambda * (J - 1.0);
}
