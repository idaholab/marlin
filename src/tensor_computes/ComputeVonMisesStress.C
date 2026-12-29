/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "ComputeVonMisesStress.h"
#include "MooseError.h"
#include "DomainAction.h"
#include "MarlinUtils.h"
#include <ATen/core/TensorBody.h>

registerMooseObject("MarlinApp", ComputeVonMisesStress);

InputParameters
ComputeVonMisesStress::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription("Compute the von Mises equivalent of the Cauchy stress.");
  params.addParam<TensorInputBufferName>("stress", "stress", "Stress tensor.");
  params.addParam<TensorInputBufferName>(
      "F",
      "Deformation gradient tensor. If supplied, `stress` is taken to be the first "
      "Piola-Kirchhoff stress and is converted to the Cauchy stress. Otherwise `stress` is taken "
      "to be the Cauchy stress.");
  params.addParam<TensorInputBufferName>(
      "out_of_plane_stress",
      "Out-of-plane normal Cauchy stress for 2D problems (e.g. plane strain). Zero (plane "
      "stress) if not supplied.");
  return params;
}

ComputeVonMisesStress::ComputeVonMisesStress(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _stress(getInputBuffer("stress")),
    _F(isParamValid("F") ? &getInputBuffer("F") : nullptr),
    _szz(isParamValid("out_of_plane_stress") ? &getInputBuffer("out_of_plane_stress") : nullptr)
{
  if (_dim != 2 && _dim != 3)
    mooseError("Unsupported problem dimension ", _dim);
  if (_szz && _dim != 2)
    paramError("out_of_plane_stress", "Only applicable to 2D problems.");
}

void
ComputeVonMisesStress::computeBuffer()
{
  using namespace MooseTensor;

  if (!_stress.defined() || (_F && !_F->defined()))
    return;

  // the stress buffer is a scalar field placeholder until the constitutive model has been evaluated
  if (_stress.dim() == _dim)
  {
    _u = torch::zeros_like(_stress);
    return;
  }
  if (_stress.dim() != _dim + 2 || _stress.size(-1) != _dim || _stress.size(-2) != _dim)
    paramError("stress", "The stress buffer does not hold a rank two tensor field.");

  // Cauchy stress sigma = P F^T / J, symmetrized against round-off
  auto sigma = _stress;
  if (_F)
    sigma = dot22(_stress, trans2(*_F)) / torch::linalg_det(*_F).unsqueeze(-1).unsqueeze(-1);
  sigma = 0.5 * (sigma + trans2(sigma));

  // sigma_v^2 = 3/2 s:s with the deviator s = sigma - p I. The deviator is formed explicitly:
  // the equivalent 3/2 sigma:sigma - 1/2 tr(sigma)^2 cancels catastrophically for nearly
  // hydrostatic stress states. In 2D the out-of-plane normal component (zero if not supplied)
  // enters the mean stress and contributes its own deviatoric part.
  auto trace = torch::sum(torch::diagonal(sigma, 0, -2, -1), -1);
  if (_szz)
    trace = trace + *_szz;
  const auto p = trace / 3.0;

  const auto s = sigma - p.unsqueeze(-1).unsqueeze(-1) * torch::eye(_dim, sigma.options());
  auto s2 = torch::sum(s * s, {-2, -1});
  if (_dim == 2)
  {
    const auto s_zz = _szz ? *_szz - p : -p;
    s2 = s2 + s_zz * s_zz;
  }

  _u = torch::sqrt(1.5 * s2);
}
