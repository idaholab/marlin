/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "GhostBC.h"
#include "FunctionInterface.h"
#include "RobinGhost.h"
#include "BoundaryData.h"

/**
 * General Robin boundary condition: a*u + b*du/dn = c on the given face,
 * where n is the outward normal. The ghost fill (fillGhostCells) and the implicit
 * solver's matrix entries share the ghost relation in RobinGhost.h, so the two cannot
 * drift apart.
 * c may vary along the face (c_function or c_buffer, see BoundaryData); a and b are constants.
 */
class TensorRobinBC : public GhostBC, public FunctionInterface
{
public:
  static InputParameters validParams();

  TensorRobinBC(const InputParameters & parameters);

  virtual void fillGhostCells(torch::Tensor & buffer,
                              unsigned int ghost_layers,
                              int64_t halo,
                              int64_t owned_extent,
                              Real dx) const override;

  /// exchange the halo of c_buffer along the face
  virtual void prepareFaceData() override;

  virtual void checkGhostLayers(unsigned int ghost_layers, Real dx) const override;

  /// the first ghost layer l < ghost_layers whose denominator a/2 + b/((2l + 1) dx) is zero,
  /// or ghost_layers if there is none
  static unsigned int zeroDenominatorLayer(Real a, Real b, Real dx, unsigned int ghost_layers);

  /// Object-independent core of fillGhostCells(), used by the instance method and the unit test.
  /// c is a scalar tensor or has the shape of a ghost slice (size 1 along face_dim). Ghost layer
  /// l uses the relation of RobinGhost.h with the spacing (2l + 1) dx.
  static void fillGhostCellsStatic(torch::Tensor & buffer,
                                   bool is_upper_face,
                                   int64_t face_dim,
                                   unsigned int ghost_layers,
                                   int64_t halo,
                                   int64_t owned_extent,
                                   Real a,
                                   Real b,
                                   const torch::Tensor & c,
                                   Real dx);

  /// the constant Robin coefficients a and b
  Real a() const { return _a; }
  Real b() const { return _b; }

protected:
  /// Robin coefficients a and b of a*u + b*du/dn = c
  const Real _a;
  const Real _b;

  /// c on the face: a constant, a function or a buffer
  const BoundaryData _c;
};
