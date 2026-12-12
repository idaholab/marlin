/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GhostBC.h"
#include "DomainAction.h"

InputParameters
GhostBC::validParams()
{
  InputParameters params = TensorOperatorBase::validParams();
  params += TensorBC::validParams();
  params.addRequiredParam<TensorInputBufferName>("buffer",
                                                 "The buffer this boundary condition applies to.");
  // the domain faces only (no wall or region)
  MooseEnum boundary(domain_face_names);
  params.addRequiredParam<MooseEnum>(
      "boundary", boundary, "Which face of the domain this boundary condition applies to.");
  params.addClassDescription("Base class for boundary conditions on a non-periodic real-space "
                             "domain edge.");
  return params;
}

GhostBC::GhostBC(const InputParameters & parameters)
  : TensorOperatorBase(parameters),
    TensorBC(parameters),
    _face(face()),
    _buffer_name(getParam<TensorInputBufferName>("buffer"))
{
  if (faceDim() >= _domain.getDim())
    paramError("boundary", "This face does not exist in a ", _domain.getDim(), "D domain.");
  if (_domain.getPeriodicDirections()[faceDim()])
    paramError("boundary", "This face lies on a periodic direction.");
}
