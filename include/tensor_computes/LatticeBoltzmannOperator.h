/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperator.h"

class LatticeBoltzmannProblem;
class Lattice;

/**
 * LatticeBoltzmannOperator object
 */
class LatticeBoltzmannOperator : public TensorOperator<>
{
public:
  static InputParameters validParams();

  LatticeBoltzmannOperator(const InputParameters & parameters);

  /**
   * The lattice Boltzmann computes index (x, y, z[, components]) in 2D and 3D alike: in 2D the
   * buffers are [Nx, Ny(, components)], and these views add a unit z axis.
   */
  /// t with a unit z axis in 2D (a view)
  torch::Tensor zView(const torch::Tensor & t) const;
  /// the owned cells of t, with a unit z axis in 2D (a view)
  torch::Tensor ownedView(const torch::Tensor & t) const;

protected:
  LatticeBoltzmannProblem & _lb_problem;
  const Lattice & _lattice;

  // owned copy of output tensor
  torch::Tensor _u_owned;

  const torch::Tensor _ex;
  const torch::Tensor _ey;
  const torch::Tensor _ez;
  const torch::Tensor _w;

  /// owned cells along x, y, z (1 along z in 2D)
  const std::vector<int64_t> & _shape;
  /// _shape with the lattice size Q appended
  const std::vector<int64_t> & _shape_q;

  // radius of the stencil
  const unsigned int _radius;

  /// binary media values where the tensor nodes are set to given value (normally zero)
  const std::vector<int> _solid_values;
};
