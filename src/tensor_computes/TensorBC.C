/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "TensorBC.h"
#include "MooseEnum.h"
#include "MooseUtils.h"

const std::string &
TensorBC::boundaryNames()
{
  static const std::string names = domain_face_names + " wall region";
  return names;
}

std::string
TensorBC::faceName(DomainFace face)
{
  return MooseUtils::toLower(MooseEnum(domain_face_names).getNames()[unsigned(face)]);
}

InputParameters
TensorBC::validParams()
{
  InputParameters params = emptyInputParameters();
  // the enum values are the DomainFace values, then wall and region; GhostBC limits it to faces
  MooseEnum boundary(boundaryNames());
  params.addRequiredParam<MooseEnum>(
      "boundary", boundary, "The domain face (or wall, region) this boundary condition acts on.");
  return params;
}

TensorBC::TensorBC(const InputParameters & parameters)
  : _boundary(static_cast<unsigned int>(int(parameters.get<MooseEnum>("boundary"))))
{
}

DomainFace
TensorBC::face() const
{
  mooseAssert(isFace(), "The boundary is not a domain face");
  return static_cast<DomainFace>(_boundary);
}
