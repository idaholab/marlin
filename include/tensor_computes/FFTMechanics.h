/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include <ATen/core/TensorBody.h>
#include "TensorOperator.h"

/**
 * Finite strain FFT mechanics solve (Newton-Krylov on the deformation gradient field).
 * Two solver paths are available: the original de Geus projection scheme (unpreconditioned CG
 * on the projected tangent) and a Newton-PCG scheme preconditioned with the Green operator of a
 * homogeneous isotropic reference medium.
 */
class FFTMechanics : public TensorOperator<>
{
public:
  static InputParameters validParams();

  FFTMechanics(const InputParameters & parameters);

  virtual void check() override;
  virtual void computeBuffer() override;

  /// FFTMechanics has iterative solving with data-dependent control flow
  virtual bool supportsJIT() const override { return false; }

  /// discrete gradient operator the deformation gradient is computed with
  const MooseEnum & gradientOperator() const { return _gradient_operator; }

protected:
  /// original de Geus projection solver
  void solveProjection();
  /// Newton-PCG solver with reference material Green operator preconditioning
  void solveReferencePCG();
  /// apply the Green operator (reference medium, or plain compatibility projection) to a real
  /// space rank two (stress like) field
  torch::Tensor applyGreen(const torch::Tensor & tau) const;

  /// Material parameters
  const torch::Tensor & _tK;
  /// shear modulus (only required for the reference material preconditioner)
  const torch::Tensor * const _tmu;

  const std::vector<int64_t> _r2_shape;

  /// current deformation gradient
  const torch::Tensor & _tF;

  /// stress
  const torch::Tensor & _tP;
  /// tangent operator
  const torch::Tensor & _tK4;

  Real _l_tol;
  unsigned int _l_max_its;
  Real _nl_rel_tol;
  Real _nl_abs_tol;
  unsigned int _nl_max_its;

  TensorOperatorBase & _constitutive_model;

  /// applied macroscopic (affine) strain
  const torch::Tensor * const _applied_macroscopic_strain;

  const bool _verbose;

  enum class Preconditioner
  {
    NONE,
    REFERENCE_MATERIAL
  } _preconditioner;
  /// maximum number of step halvings in the Newton line search (0 disables the line search)
  const unsigned int _max_backtracks;
  /// discrete gradient operator (FOURIER or ROTATED)
  const MooseEnum _gradient_operator;

  /// discrete gradient wave vector (complex dtype, zero for modes excluded from the solve)
  torch::Tensor _q;
  /// 1/|q|^2 (zero where q is zero), with a trailing singleton dimension
  torch::Tensor _inv_q2;
  /// reference medium shear modulus and (lambda0+mu0)/(lambda0+2*mu0)
  Real _ref_mu = 1.0;
  Real _ref_c = 0.0;

  using TensorOperatorBase::_dim;
  using TensorOperatorBase::_domain;
};
