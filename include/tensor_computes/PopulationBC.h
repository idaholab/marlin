/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "LatticeBoltzmannOperator.h"
#include "TensorBC.h"

/**
 * Base class for the lattice Boltzmann boundary conditions, which rewrite the distributions of
 * `buffer` after streaming: on a domain face (left: x = 0, right: x = nx - 1, bottom: y = 0, top:
 * y = ny - 1, front: z = 0, back: z = nz - 1) where this rank owns it, on the solid `wall` of the
 * binary media, or on a `region` of it. A wall or region boundary can replace any face boundary
 * by putting an obstacle at that face.
 */
class PopulationBC : public LatticeBoltzmannOperator, public TensorBC
{
public:
  static InputParameters validParams();

  PopulationBC(const InputParameters & parameters);

  /// set up what needs the solid mask; the problem calls this once the initial conditions have
  /// written the media
  void initialize();

  virtual void computeBuffer() override;

protected:
  /// rewrite the distributions on a domain face this rank owns
  virtual void apply(DomainFace face) = 0;
  /// rewrite the distributions on the solid wall of the binary media
  virtual void applyWall() {}
  /// rewrite the distributions on the region region_id of the binary media
  virtual void applyRegion() {}

  /// the solid-mask setup of a derived class, run by initialize()
  virtual void initBoundary() {}

  /// the index of the owned cell layer at face along its axis
  int64_t faceIndex(DomainFace face) const;
  /// the index of the owned cell layer `layers` cells inside the domain from face
  int64_t inwardIndex(DomainFace face, int64_t layers) const;

  /// true if the media on this rank (with its ghost layers) has a cell of the given value
  bool mediaHas(int value) const;

  /// the media with the wall layer marked -1 (SolidMask::wallLayer)
  const torch::Tensor & wallLayer() const;
  /// per DomainFace: whether this rank's owned block touches it
  std::array<bool, 6> ownedFaces() const;
  /// index columns (x, y, z) of the owned cells where the media equals node; -1 is the wall layer
  const std::vector<torch::indexing::TensorIndex> & maskIndex(int node) const;

  /// true if this rank has cells of the wall (or region) boundary
  bool _owns_wall = false;
  bool _owns_region = false;

  /// the media value of the face cells a face boundary acts on (-1: every face cell), and the
  /// face cells outside it (built at the first application)
  const int _face_region;
  torch::Tensor _face_region_mask;
};
