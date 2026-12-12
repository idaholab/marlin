/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "PopulationBC.h"

/// what an LBMZouHeBCTempl prescribes on a domain face
enum class LBMZouHeBCKind
{
  /// the density (zeroth moment); the normal velocity follows (LBMZouHeDensityBC)
  DENSITY,
  /// the normal velocity (first moment); the density follows (LBMZouHeVelocityBC)
  VELOCITY
};

/**
 * Zou-He boundary condition on a domain face. With u the velocity along the face's axis (+x, +y
 * or +z), the density and u satisfy rho (1 - u) = sum_neutral f + 2 sum_outgoing f on a lower
 * face and rho (1 + u) = ... on an upper one; the template parameter says which of them is
 * given. The incoming populations are then f_i = f_opp(i) + 2 w_i / cs2 e_i rho u along the axis.
 * D2Q9 uses the Zou-He formulas with the tangential correction instead.
 */
template <LBMZouHeBCKind kind>
class LBMZouHeBCTempl : public PopulationBC
{
public:
  static InputParameters validParams();

  LBMZouHeBCTempl(const InputParameters & parameters);

  void computeBuffer() override;

protected:
  void apply(DomainFace face) override;

  /// any lattice: the incoming populations from the neutral and outgoing sums
  void genericFace(DomainFace face);

  /// D2Q9: the Zou-He formulas with the tangential correction
  void d2q9Face(DomainFace face);

  /// D2Q9 velocity on the left face: the (optionally perturbed) inlet velocity, [ny, 1]
  const torch::Tensor & inletVelocity();

  const torch::Tensor & _f;
  torch::Tensor _f_owned;
  /// the prescribed density (DENSITY) or normal velocity (VELOCITY)
  const Real _value;
  /// perturb the D2Q9 inlet velocity on the left face (VELOCITY)
  const bool _perturb;
  torch::Tensor _u_x_perturbed;

  /// per face: the directions with no component along its axis, and those leaving the domain
  std::array<torch::Tensor, 6> _neutral, _outgoing;
  /// per face: the incoming directions, their opposites, and 2 w_i / cs2 e_i along the axis
  std::array<std::vector<Real>, 6> _incoming_factor;
  std::array<std::vector<int64_t>, 6> _incoming_host, _incoming_opposite_host;
};

typedef LBMZouHeBCTempl<LBMZouHeBCKind::DENSITY> LBMZouHeDensityBC;
typedef LBMZouHeBCTempl<LBMZouHeBCKind::VELOCITY> LBMZouHeVelocityBC;
