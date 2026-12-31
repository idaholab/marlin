/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "Stencil.h"
#include <string>
#include <vector>

/**
 * Mixin interface for TensorComputes whose action is a linear, known
 * finite-difference stencil (e.g. CentralLaplacian). This is NOT a
 * TensorOperatorBase subclass; it is multiply-inherited alongside
 * TensorOperator<T> by operators that can expose their stencil for uses
 * beyond matrix-free evaluation (e.g. assembling a preconditioner matrix).
 */
class LinearFDOperator
{
public:
  virtual ~LinearFDOperator() = default;

  /**
   * Returns this operator's stencil, whose coefficients are exactly those the operator's own
   * matrix-free action applies.
   */
  virtual Stencil stencilAt() const = 0;

  /**
   * The same stencil rediscretized on a grid with the given spacing (one entry
   * per dimension). Implicit solvers use it to build coarse multigrid levels.
   */
  virtual Stencil stencilAt(const std::vector<Real> & grid_spacing) const = 0;

  /**
   * The stencil's offsets. Unlike stencilAt() they are available before the buffers are
   * allocated (a variable coefficient is read from a buffer), e.g. in a solver's constructor.
   */
  virtual std::vector<std::vector<int>> stencilOffsets() const { return stencilAt().offsets(); }

  /// Definiteness of the operator's action A (as written, before any sign change)
  enum class Definiteness
  {
    POSITIVE_DEFINITE,
    /// symmetric positive semidefinite, nullspace = constants (e.g. -Laplacian, periodic)
    POSITIVE_SEMIDEFINITE,
    /// neither of the above (indefinite or non-symmetric)
    OTHER
  };

  virtual Definiteness definiteness() const = 0;

  /// How the operator closes a non-periodic domain face of its input
  enum class FaceClosure
  {
    /// it applies its stencil to the ghost layers the boundary condition fills
    GHOSTS,
    /// it applies a Laplacian twice and reflects the intermediate Laplacian's ghosts (the
    /// biharmonic's face pairs), which a Dirichlet or Neumann face supports, not a Robin face
    LAPLACIAN_PAIRS,
    /// none: the operator supports periodic domains only (in an implicit solve)
    PERIODIC_ONLY
  };

  virtual FaceClosure faceClosure() const { return FaceClosure::GHOSTS; }

  /// Name of the buffer the operator acts on
  virtual const std::string & inputBufferName() const = 0;

  /**
   * The cell-centered coefficient field of a variable-coefficient operator on this rank's owned
   * block, which an implicit solver restricts to its coarse levels as the mean over the
   * children. Undefined (the default) for an operator whose stencil does not depend on a field.
   */
  virtual torch::Tensor ownedCoefficient() const { return {}; }

  /**
   * The stencil on a grid with the given spacing from the coefficient on that grid's owned block
   * with one halo layer (Marlin axis order), for an operator with an ownedCoefficient().
   */
  virtual Stencil stencilFromCoefficient(const torch::Tensor & /*coefficient*/,
                                         const std::vector<Real> & grid_spacing) const
  {
    return stencilAt(grid_spacing);
  }

  /**
   * Contribution r of this operator to the right-hand side of the implicit
   * system sum_i A_i u = sum_i r_i + f, evaluated on the owned cells before the
   * solve. Undefined (the default) means no contribution.
   */
  virtual torch::Tensor rhsContribution() const { return {}; }
};
