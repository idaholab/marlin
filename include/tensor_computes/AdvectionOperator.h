/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperator.h"

/**
 * -factor * div(u T) in finite-volume flux form with upwinding, an explicit term (e.g. the source
 * of an ImplicitFDSolver). The flux through a cell face is u_f T_up, with u_f the mean of the two
 * cells' velocity components normal to the face and T_up the value of the cell u_f comes from:
 * first order with limiter = none, or with a limiter the second-order value T + (1 - |C|) s / 2
 * extrapolated to the face from that cell, with s its slope limited from the differences to its
 * two neighbors (zero at an extremum) and C = u_f dt / h the Courant number of the solve's step
 * (the Lax-Wendroff correction of forward Euler). A face next to a solid cell of the problem's
 * media has no flux (and no difference for the slopes). A non-periodic domain face is a wall (no
 * flux) unless it is listed in open_boundaries: there the face velocity is the boundary cell's own,
 * inflow carries T's face value from its boundary condition and outflow the cell's (face) value.
 *
 * The slopes of the cells in the halo come from the ranks that own them: computeBuffer writes the
 * owned cells' slopes to a buffer per axis (<name>_slope_x, ...) and exchanges its halo, so the
 * scheme needs one ghost layer of T only, as on a lattice Boltzmann grid.
 */
class UpwindAdvection : public TensorOperator<torch::Tensor>
{
public:
  static InputParameters validParams();

  UpwindAdvection(const InputParameters & parameters);

  virtual void check() override;

  virtual void computeBuffer() override;

  /// the velocity's halo exchange is an MPI call
  virtual bool supportsJIT() const override { return false; }

protected:
  /// the faces of the owned cells normal to axis: the owned cells along the other axes, and along
  /// axis the owned cells and one more, starting one cell below (shift 0, the lower cell of each
  /// face) or at the first owned cell (shift 1, the upper cell)
  torch::Tensor faceBlock(const torch::Tensor & t, unsigned int axis, int64_t shift) const;

  /// build _closed, once the media is final
  void buildClosedFaces();

  /// the limited slope of cells whose differences to their lower and upper neighbors are a and b
  torch::Tensor limitedSlope(const torch::Tensor & a, const torch::Tensor & b) const;

  /// input buffer name and T
  const TensorInputBufferName _input_name;
  const torch::Tensor & _u_in;
  /// velocity buffer name and u (a trailing component axis of at least dim entries)
  const TensorInputBufferName _velocity_name;
  const torch::Tensor & _velocity;
  /// prefactor
  const Real _factor;
  /// open (inflow or outflow) domain faces, by DomainFace
  std::array<bool, 6> _open{};

  /// slope limiter of the face values (NONE: first-order upwind)
  enum class Limiter
  {
    NONE,
    MINMOD,
    VAN_LEER,
    MC
  };
  const Limiter _limiter;
  /// per axis, the slope buffer's name and tensor (with a limiter)
  std::vector<std::string> _slope_names;
  std::vector<torch::Tensor *> _slopes;

  /// per axis, the faces with no flux (next to a solid cell, or a wall on a domain face this rank
  /// owns); undefined if there are none
  std::vector<torch::Tensor> _closed;
  bool _closed_built = false;
};
