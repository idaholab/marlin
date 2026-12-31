/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LatticeBoltzmannOperator.h"
#include "Lattice.h"

InputParameters
LatticeBoltzmannOperator::validParams()
{
  InputParameters params = TensorOperator::validParams();
  params.addParam<std::vector<int>>(
      "solid_values",
      {0},
      "Binary media values where the output buffer is reset to zero. Use this to confine a "
      "fluid to its own region when several fluids share one binary media, e.g. '0 2' for "
      "the fluid that lives where binary_media == 1.");
  params.addClassDescription("LatticeBoltzmannOperator object.");
  return params;
}

LatticeBoltzmannOperator::LatticeBoltzmannOperator(const InputParameters & parameters)
  : TensorOperator(parameters),
    _lattice(_tensor_problem.getLattice()),
    _ex(_lattice._ex.clone().reshape({1, 1, 1, _lattice._q})),
    _ey(_lattice._ey.clone().reshape({1, 1, 1, _lattice._q})),
    _ez(_lattice._ez.clone().reshape({1, 1, 1, _lattice._q})),
    _w(_lattice._weights.clone().reshape({1, 1, 1, _lattice._q})),
    _shape(_tensor_problem.getOwnedShape()),
    _shape_q(_tensor_problem.getOwnedShapeQ()),
    _radius(_tensor_problem.getLatticeGhostRadius()),
    _solid_values(getParam<std::vector<int>>("solid_values"))
{
  if (std::find(_solid_values.begin(), _solid_values.end(), 0) == _solid_values.end())
    paramError("solid_values", "Must contain 0, the value of solid cells.");

  // the solid cells are filled from the media (SolidMask): whatever writes it, e.g. an initial
  // condition, runs first
  if (!_tensor_problem.mediaName().empty())
    _requested_buffers.insert(_tensor_problem.mediaName());
  if (_lattice.dim() != _dim)
    mooseError("The ",
               _lattice.dim(),
               "D lattice '",
               _lattice.name(),
               "' does not match the ",
               _dim,
               "D domain.");
}

torch::Tensor
LatticeBoltzmannOperator::zView(const torch::Tensor & t) const
{
  return _dim == 2 ? t.unsqueeze(2) : t;
}

torch::Tensor
LatticeBoltzmannOperator::ownedView(const torch::Tensor & t) const
{
  return zView(::ownedView(t, _dim, _radius));
}
