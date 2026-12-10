/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorProblem.h"

/**
 * Problem object for solving lattice Boltzmann problems
 */
class LatticeBoltzmannProblem : public TensorProblem
{
public:
  static InputParameters validParams();

  LatticeBoltzmannProblem(const InputParameters & parameters);

  void addTensorBoundaryCondition(const std::string & compute_name,
                                  const std::string & name,
                                  InputParameters & parameters);

  // setup stuff
  void init() override;

  // main loop
  void execute(const ExecFlagType & exec_type) override;

  const int & getTotalSteps() const { return _t_total; }

  const unsigned int & getGhostRadius() const { return _ghost_radius; }

  /// owned cells along x, y, z (1 along z in 2D)
  const std::vector<int64_t> & getOwnedShape() const { return _owned_shape; }
  /// getOwnedShape() with the lattice size Q appended
  const std::vector<int64_t> & getOwnedShapeQ() const { return _owned_shape_q; }

protected:
  void latticeAdded() override;

  void computeLBMResidual();

  /// residual monitoring
  const bool _is_residual_compute;
  torch::Tensor _residual_tensor;
  torch::Tensor _residual_tensor_previous;
  Real _convergence_residual = 1;

  ///
  std::vector<int64_t> _owned_shape;
  std::vector<int64_t> _owned_shape_q;

  /// bc objects
  TensorComputeList _bcs;

  /// computes run every substep: the solver's root compute if there is a solver, else all computes
  TensorComputeList _substep_computes;

  /// radius of ghost layers
  unsigned int _ghost_radius = 0;

  const Real _A_1 = 0.6;
  const Real _A_2 = 0.9;

  /// total number of time steps taken
  int _t_total = 0;

  /// lbm substeps
  const unsigned int _lbm_substeps;

  /// log interval for substeps
  const unsigned int _log_interval;

  /// lbm convergence tolerance
  const Real _tolerance;
};
