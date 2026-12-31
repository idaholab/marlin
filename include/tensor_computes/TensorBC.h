/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "GridHelpers.h"
#include "InputParameters.h"

/**
 * What every boundary condition in [TensorComputes/BCs] has: the `boundary` it acts on, a domain
 * face (in DomainFace order) or, for the population boundary conditions, the solid `wall` of the
 * binary media or a `region` of it. Mixed into GhostBC and PopulationBC.
 */
class TensorBC
{
public:
  static InputParameters validParams();

  TensorBC(const InputParameters & parameters);

  /// the input-file names of the boundaries: the faces, then wall and region
  static const std::string & boundaryNames();

  /// input-file name of a face ("left", "right", ...)
  static std::string faceName(DomainFace face);

  /// true if the boundary is a domain face (not wall or region)
  bool isFace() const { return _boundary < 6; }
  bool isWall() const { return _boundary == 6; }
  bool isRegion() const { return _boundary == 7; }

  /// the domain face (only if isFace())
  DomainFace face() const;

protected:
  /// the boundary: a DomainFace (0-5), wall (6) or region (7)
  const unsigned int _boundary;
};
