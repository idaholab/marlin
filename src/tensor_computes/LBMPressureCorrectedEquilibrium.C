/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMPressureCorrectedEquilibrium.h"

using namespace torch::indexing;

registerMooseObject("MarlinApp", LBMPressureCorrectedEquilibrium);

InputParameters
LBMPressureCorrectedEquilibrium::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();
  params.addClassDescription(
      "Compute object for correcting the equilibrium distribution function for phase field model.");
  params.addRequiredParam<TensorInputBufferName>("rho", "LBM density");
  params.addRequiredParam<TensorInputBufferName>("velocity", "LBM fluid velocity");
  params.addRequiredParam<TensorInputBufferName>("pressure",
                                                 "Pressure computed from phase field model");
  return params;
}

LBMPressureCorrectedEquilibrium::LBMPressureCorrectedEquilibrium(const InputParameters & parameters)
  : LatticeBoltzmannOperator(parameters),
    _rho(getInputBuffer("rho", _radius)),
    _velocity(getInputBuffer("velocity", _radius)),
    _pressure(getInputBuffer("pressure", _radius))
{
}

void
LBMPressureCorrectedEquilibrium::computeBuffer()
{
  const int64_t N = _u.numel() / _lattice._q;
  const int Q = _lattice._q;

  auto rho_flat = _rho.reshape({N, 1});
  auto p_flat = _pressure.reshape({N, 1});
  auto u_flat = _u.view({N, Q});
  auto w_flat = _w.view({1, Q});

  // rho * s_i(u) directly into u_flat
  _lattice.equilibriumVelocityTerms(_velocity, u_flat);
  u_flat.mul_(w_flat);
  u_flat.mul_(rho_flat);

  // pressure term: (p / cs2) * w_i
  auto p_scaled = p_flat / _lattice.cs2();

  // addcmul_ computes: u_flat + (p_scaled * w_flat) without allocating the [N, Q] intermediate!
  u_flat.addcmul_(p_scaled, w_flat, /*value=*/1.0);

  // correct i = 0: subtract p / cs2
  u_flat.select(/*dim=*/1, /*index=*/0).sub_(p_scaled.squeeze(-1));

  _u_owned = ownedView(_u);
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}
