/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "PopulationBC.h"

/// what an LBMEquilibriumBCTempl prescribes at the boundary
enum class LBMEquilibriumBCKind
{
  /// the boundary value of the zeroth moment (LBMDirichletBC)
  VALUE,
  /// the boundary gradient of the zeroth moment, added to its value at the cell (LBMNeumannBC)
  GRADIENT
};

/**
 * Non-equilibrium bounce-back boundary condition: f = f_eq(boundary moment, u) + f_old - f_eq,
 * with the boundary moment from the template parameter:
 * - LBMDirichletBC: the given value; on a face it sets every direction
 * - LBMNeumannBC: the cell's moment plus the given gradient; on a face it sets the incoming
 *   directions only
 * On `wall` and `region` both set every direction of the marked cells.
 */
template <LBMEquilibriumBCKind kind>
class LBMEquilibriumBCTempl : public PopulationBC
{
public:
  static InputParameters validParams();

  LBMEquilibriumBCTempl(const InputParameters & parameters);

  void computeBuffer() override;

protected:
  void initBoundary() override;

  void apply(DomainFace face) override;
  void applyWall() override;
  void applyRegion() override;

  /// boundary equilibrium at the given nodes only: velocity [..., dim], rho [...] -> [..., Q]
  torch::Tensor boundaryEquilibrium(const torch::Tensor & velocity, const torch::Tensor & rho);
  /// boundary equilibrium on the face index of dimension dim
  torch::Tensor faceEquilibrium(int64_t dim, int64_t index);
  /// boundary equilibrium at the indexed nodes
  torch::Tensor nodeEquilibrium(const std::vector<torch::indexing::TensorIndex> & index);

  /// all directions of the cells of the wall layer or the region
  void markedBoundary();

  const std::vector<torch::Tensor> & _f_old;
  torch::Tensor _f_old_owned;

  const torch::Tensor & _feq;
  const torch::Tensor & _rho;
  const torch::Tensor & _velocity;
  /// the boundary value (VALUE) or gradient (GRADIENT)
  const Real & _boundary_value;
  int _region_id = 0;

  /// index columns (x, y, z) of the cells of the wall layer or the region
  std::vector<torch::indexing::TensorIndex> _boundary_index;

  torch::Tensor _feq_owned;

  /// the incoming directions at each face, by DomainFace (GRADIENT)
  std::array<torch::Tensor, 6> _face_dirs;
};

typedef LBMEquilibriumBCTempl<LBMEquilibriumBCKind::VALUE> LBMDirichletBC;
typedef LBMEquilibriumBCTempl<LBMEquilibriumBCKind::GRADIENT> LBMNeumannBC;
