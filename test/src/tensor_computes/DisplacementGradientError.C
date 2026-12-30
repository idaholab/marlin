/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "DisplacementGradientError.h"
#include "DomainAction.h"
#include "MarlinUtils.h"

registerMooseObject("MarlinApp", DisplacementGradientError);

InputParameters
DisplacementGradientError::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription(
      "Largest component of the difference between the deformation gradient and the rotated "
      "finite difference gradient of the nodal displacements in every cell.");
  params.addRequiredParam<TensorInputBufferName>(
      "displacements", "Nodal displacements on the oversized nodal grid.");
  params.addRequiredParam<TensorInputBufferName>("F", "Deformation gradient tensor.");
  return params;
}

DisplacementGradientError::DisplacementGradientError(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _displacements(getInputBuffer("displacements")),
    _deformation_gradient_tensor(getInputBuffer("F"))
{
}

void
DisplacementGradientError::computeBuffer()
{
  const auto & u = _displacements;
  const auto & F = _deformation_gradient_tensor;
  const auto & n = _domain.getLocalGridSize();
  const auto & h = _domain.getGridSpacing();

  for (const auto d : make_range(_dim))
    if (u.size(d) != n[d] + 1)
      mooseError("The displacement buffer has ",
                 u.size(d),
                 " nodes along axis ",
                 d,
                 ", expected ",
                 n[d] + 1,
                 ".");

  // Willot's rotated scheme: the cell gradient along j is the difference along j of the nodal
  // values averaged over the cell faces normal to j
  std::vector<torch::Tensor> columns;
  for (const auto j : make_range(_dim))
  {
    auto g = u;
    for (const auto d : make_range(_dim))
    {
      const auto lower = g.narrow(d, 0, n[d]);
      const auto upper = g.narrow(d, 1, n[d]);
      g = d == j ? (upper - lower) / h(d) : (upper + lower) / 2.0;
    }
    columns.push_back(g);
  }

  // H_ij = D_j u_i
  const auto H = torch::stack(columns, -1);
  _u = torch::amax(torch::abs(F - torch::eye(_dim, F.options()) - H), {-2, -1});
}
