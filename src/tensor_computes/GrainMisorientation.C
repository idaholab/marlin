/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GrainMisorientation.h"

#include "GrainOrientation.h"

registerMooseObject("MarlinApp", GrainMisorientation);

InputParameters
GrainMisorientation::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription(
      "Misorientation angle between two unit quaternion fields (components w x y z in a "
      "trailing dimension), optionally reduced by cubic crystal symmetry.");
  params.addRequiredParam<TensorInputBufferName>("quaternion_a", "First quaternion buffer.");
  params.addRequiredParam<TensorInputBufferName>("quaternion_b", "Second quaternion buffer.");
  MooseEnum symmetry("none cubic", "none");
  params.addParam<MooseEnum>("symmetry", symmetry, "Crystal symmetry used to reduce the angle.");
  params.addParam<Real>("background_value",
                        0.0,
                        "Value where either quaternion is zero (no grain on that order "
                        "parameter near the cell).");
  params.addParam<bool>("degrees", false, "Return the angle in degrees instead of radians.");
  return params;
}

GrainMisorientation::GrainMisorientation(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _qa(getInputBuffer("quaternion_a")),
    _qb(getInputBuffer("quaternion_b")),
    _cubic(getParam<MooseEnum>("symmetry") == "cubic"),
    _background_value(getParam<Real>("background_value")),
    _degrees(getParam<bool>("degrees"))
{
}

void
GrainMisorientation::computeBuffer()
{
  const Real scale = _degrees ? 180.0 / libMesh::pi : 1.0;
  if (_qa.dim() < 1 || _qa.size(-1) != 4 || !_qa.sizes().equals(_qb.sizes()))
    mooseError("The quaternion buffers must have identical shapes with 4 components in the "
               "trailing dimension.");
  _u = GrainOrientation::misorientationAngle(_qa, _qb, _cubic, _background_value / scale) * scale;
}
