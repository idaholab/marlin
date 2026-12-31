/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "SplitOperatorBase.h"

/**
 * Exponential Time Differencing Runge-Kutta solver (fourth order), the scheme of Cox and
 * Matthews (2002).
 */
class ETDRK4Solver : public SplitOperatorBase
{
public:
  static InputParameters validParams();

  ETDRK4Solver(const InputParameters & parameters);

  /// the scheme's coefficients for the linear reciprocal L and the step h, with z = L h
  struct Coefficients
  {
    /// e^z and e^{z/2}
    torch::Tensor exp, exp_half;
    /// weights of the four nonlinear evaluations in the update
    torch::Tensor f1, f2, f3;
    /// (e^{z/2} - 1) / L, the weight of the nonlinear terms in the stages
    torch::Tensor q;
  };

  static Coefficients coefficients(const torch::Tensor & L, Real h);

protected:
  virtual void substep() override;

  /// the coefficients of each variable, and the L tensor, its version and h they were built for
  struct CachedCoefficients
  {
    Coefficients c;
    torch::Tensor L;
    int64_t version = -1;
    Real h = 0.0;
  };
  std::vector<CachedCoefficients> _cache;
};
