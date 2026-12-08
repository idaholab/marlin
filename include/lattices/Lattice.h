/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "torch/torch.h"
#include "MooseObject.h"

#include "MarlinTypes.h"
#include "MarlinUtils.h"
#include "Stencil.h"
#include "GridHelpers.h"

/**
 * Base class for lattice Boltzmann lattices (velocity sets such as D2Q9), owned by the
 * TensorProblem
 */

class Lattice : public MooseObject
{
public:
  static InputParameters validParams();

  Lattice(const InputParameters & parameters);

public:
  /// number of velocities, and of spatial dimensions
  int _q;
  unsigned int _dim;
  torch::Tensor _ex;
  torch::Tensor _ey;
  torch::Tensor _ez;
  torch::Tensor _weights;
  torch::Tensor _M;
  torch::Tensor _M_inv;
  torch::Tensor _S;

  // incoming unknown distribution functions at every face
  torch::Tensor _top;
  torch::Tensor _bottom;
  torch::Tensor _left;
  torch::Tensor _right;
  torch::Tensor _front;
  torch::Tensor _back;

  // indices of opposite directions
  torch::Tensor _op;

  // further elaborate boundaries
  torch::Tensor _neutral_x;       // the ones with ex = 0
  torch::Tensor _neutral_x_pos_y; // the ones with ex = 0 and +ey
  torch::Tensor _neutral_x_neg_y; // the ones with ex = 0 and -ey
  torch::Tensor _neutral_x_pos_z; // the ones with ex = 0 and +ez
  torch::Tensor _neutral_x_neg_z; // the ones with ex = 0 and -ez

  // indices of shear viscosity relaxation
  torch::Tensor _id_kinematic_visc;

  /// host (CPU) copies of the lattice tables, for scalar lookups in per-step loops
  /// (item() on a device tensor is a host-device synchronization)
  struct HostTables
  {
    std::vector<int64_t> ex, ey, ez, op, left, right, bottom, top, front, back;
    std::vector<Real> weights;
  };

  /// host tables, built on first use (after the derived lattice has filled the tensors)
  const HostTables & host() const;

  /// lattice speed of sound 1/sqrt(3), and its square and fourth power as the LBM computes use
  /// them (cs2 = cs * cs is 2 ulp above 1/3)
  static Real cs() { return _cs; }
  static Real cs2() { return _cs2; }
  static Real cs4() { return _cs4; }

  /// number of spatial dimensions (2 for D2Q9, 3 for D3Q19 and D3Q27)
  unsigned int dim() const { return _dim; }

  /// lattice velocities as floating point, [Q, dim] (row i is e_i)
  const torch::Tensor & velocities() const;

  /// force projection matrix E w / cs2, [dim, Q]: v_flat [N, dim] @ it gives w_i (e_i . v) / cs2
  const torch::Tensor & forceProjection() const;

  /**
   * Second-order equilibrium
   *   f_i = w_i rho (1 + e_i.u / cs2 + (e_i.u)^2 / (2 cs4) - u.u / (2 cs2))
   * written into out, [..., Q] with leading entries N = out.numel() / Q. velocity is [..., >= dim]
   * (only the first dim components are used) and rho is any tensor of N entries, or undefined
   * for rho = 1. Allocates nothing of size [N, Q] beyond out.
   */
  void
  equilibrium(const torch::Tensor & rho, const torch::Tensor & velocity, torch::Tensor & out) const;

  /// the same equilibrium as a new tensor, [..., Q] with the leading shape of velocity
  torch::Tensor equilibrium(const torch::Tensor & rho, const torch::Tensor & velocity) const;

  /// the velocity terms of the second-order equilibrium bracket (without the 1, the weights and
  /// rho), written into out (flat [N, Q]): e_i.u / cs2 + (e_i.u)^2 / (2 cs4) - u.u / (2 cs2)
  void equilibriumVelocityTerms(const torch::Tensor & velocity, torch::Tensor & out_flat) const;

  /**
   * First-order equilibrium f_i = w_i phi (1 + e_i.u / cs2), written into out ([..., Q]); for a
   * scalar advected by u (phase field, temperature)
   */
  void firstOrderEquilibrium(const torch::Tensor & phi,
                             const torch::Tensor & velocity,
                             torch::Tensor & out) const;

  /// incoming directions at a domain face (the populations streaming in from outside), and the
  /// opposite of each; both empty if the lattice has none there (e.g. FRONT/BACK of D2Q9)
  struct Incoming
  {
    torch::Tensor dirs;
    torch::Tensor opposite;
  };
  Incoming incoming(DomainFace face) const;

  /**
   * Builds (does not apply) the stencil of the isotropic first derivative along axis on a
   * dim-dimensional grid of unit spacing,
   * d phi / dx_axis ~ (1/cs2) sum_i w_i e_{i,axis} phi(x + e_i), with cs2 = 1/3. Directions with
   * e_{i,axis} = 0 drop out.
   */
  Stencil isotropicGradientStencil(unsigned int dim, unsigned int axis) const;

  /**
   * Builds (does not apply) the stencil of the isotropic Laplacian on a dim-dimensional grid
   * of unit spacing, lap phi ~ (2/cs2) sum_i w_i [phi(x + e_i) - phi(x)], with cs2 = 1/3 and the
   * center weight folded into a single entry.
   */
  Stencil isotropicLaplacianStencil(unsigned int dim) const;

  /// the same stencils from explicit tables (velocity components per direction, weights)
  static Stencil isotropicGradientStencil(const std::array<std::vector<int64_t>, 3> & e,
                                          const std::vector<Real> & weights,
                                          unsigned int dim,
                                          unsigned int axis);
  static Stencil isotropicLaplacianStencil(const std::array<std::vector<int64_t>, 3> & e,
                                           const std::vector<Real> & weights,
                                           unsigned int dim);

private:
  mutable std::optional<HostTables> _host;
  /// [Q, dim] velocities and [dim, Q] force projection, built on first use
  mutable torch::Tensor _velocities;
  mutable torch::Tensor _force_projection;

  static inline const Real _cs = 1.0 / std::sqrt(3.0);
  static inline const Real _cs2 = _cs * _cs;
  static inline const Real _cs4 = _cs2 * _cs2;
};
