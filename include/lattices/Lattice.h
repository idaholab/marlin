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

#include <array>
#include <optional>
#include "MarlinTypes.h"
#include "MarlinUtils.h"
#include "Stencil.h"

/**
 * Base class for lattice Boltzmann lattices (velocity sets such as D2Q9)
 */

class Lattice : public MooseObject
{
public:
  static InputParameters validParams();

  Lattice(const InputParameters & parameters);

public:
  int _q;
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

  torch::Tensor _neutral_y; // the ones with ey = 0
  torch::Tensor _neutral_z; // // the ones with ez = 0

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

  /// squared lattice speed of sound
  static constexpr Real cs2() { return 1.0 / 3.0; }

  /**
   * Builds (does not apply) the stencil of the isotropic first derivative along axis on a
   * dim-dimensional grid of unit spacing,
   * d phi / dx_axis ~ (1/cs2) sum_i w_i e_{i,axis} phi(x + e_i). Directions with
   * e_{i,axis} = 0 drop out.
   */
  Stencil isotropicGradientStencil(unsigned int dim, unsigned int axis) const;

  /**
   * Builds (does not apply) the stencil of the isotropic Laplacian on a dim-dimensional grid
   * of unit spacing, lap phi ~ (2/cs2) sum_i w_i [phi(x + e_i) - phi(x)], with the center
   * weight folded into a single entry.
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
};
