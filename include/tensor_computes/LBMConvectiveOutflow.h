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
 * Convective outflow boundary condition for lattice Boltzmann method.
 */
class LBMConvectiveOutflow : public PopulationBC
{
public:
  static InputParameters validParams();

  LBMConvectiveOutflow(const InputParameters & parameters);

  void computeBuffer() override;

protected:
  void apply(DomainFace face) override;

  void applyConvectiveOutflow(int dim, int64_t b_idx, int64_t n_idx);
  void precomputeConvectionVelocity();

  const std::vector<torch::Tensor> & _f_old;
  torch::Tensor _f_old_owned;
  const bool _auto_velocity;
  const Real _uc_value;

  /// Pre-computed convection velocity (global mean), computed before boundary dispatch
  torch::Tensor _uc_computed;
};
