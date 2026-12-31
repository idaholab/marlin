/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "PopulationBC.h"

/**
 * Non-equilibrium extrapolation boundary condition (Guo et al., 2002)
 */
class LBMNonEquilibriumExtrapolation : public PopulationBC
{
public:
  static InputParameters validParams();

  LBMNonEquilibriumExtrapolation(const InputParameters & parameters);

  void computeBuffer() override;

protected:
  void apply(DomainFace face) override;

  torch::Tensor computeDensitySlice(const torch::Tensor & f_slice) const;
  torch::Tensor computeVelocitySlice(const torch::Tensor & f_slice,
                                     const torch::Tensor & rho_slice) const;
  void applyNEE(int dim, int64_t b_idx, int64_t n1_idx, int64_t n2_idx);

  const MooseEnum _prescribe_type;
  const int _order;
  /// prescribed velocity components (prescribe_type = velocity)
  const std::array<Real, 3> _prescribed_u;
  const Real _prescribed_rho;
};
